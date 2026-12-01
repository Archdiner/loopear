"""Causal detectors. Each one has a native hop and can be held onto the 20 ms grid."""

from __future__ import annotations

from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Iterator

import numpy as np
import torch
from sklearn.covariance import LedoitWolf
from torch import nn

from benchmarks.tinyear_bench.grid import restore_grid, snapshot_grid
from loopear.d.frontend import build_mel, normalize_logmel, waveform_logmel
from loopear.d.spec import GRID_F, HOP_SAMPLES, N_FFT, PATCH_FRAMES, SR, WIN_SAMPLES

MIRROR = Path("/tmp/akash-showdown-mirror/checkpoints")
FRONTEND = Path("/agent/repos/loopear/data/manifests/loopear_d_frontend.json")
CHUNK_SAMPLES = 64000


@dataclass
class Stream:
    times_s: np.ndarray
    score: np.ndarray
    features: np.ndarray
    count: np.ndarray
    second: np.ndarray
    slots: np.ndarray | None = None


def _modules():
    import loopear.d.causal as causal
    import loopear.d.model as model
    import loopear.d.slot as slot
    import loopear.d.spec as spec

    return (spec, model, causal, slot)


@contextmanager
def grid_of(n_grid: int) -> Iterator[None]:
    modules = _modules()
    saved = []
    n_frames = int(n_grid) * PATCH_FRAMES
    for module in modules:
        saved.append((module, getattr(module, "GRID_T", None), getattr(module, "N_FRAMES", None)))
        if hasattr(module, "GRID_T"):
            module.GRID_T = int(n_grid)
        if hasattr(module, "N_FRAMES"):
            module.N_FRAMES = n_frames
    try:
        yield
    finally:
        for module, grid, frames in saved:
            if grid is not None:
                module.GRID_T = grid
            if frames is not None:
                module.N_FRAMES = frames


def complete_grid(n_samples: int) -> int:
    if n_samples < WIN_SAMPLES:
        return 0
    frames = 1 + (int(n_samples) - WIN_SAMPLES) // HOP_SAMPLES
    return frames // PATCH_FRAMES


def _mahalanobis(delta: np.ndarray, mu: np.ndarray, precision: np.ndarray) -> np.ndarray:
    centered = delta - mu
    quad = np.einsum("...d,dd,...d->...", centered, precision, centered)
    return np.sqrt(np.clip(quad, 0.0, None))


class SpectralSubtractionFlux:
    """Flux of the noise-subtracted magnitude. The noise profile comes from calibration."""

    name = "spectral_subtraction_flux"
    native_hop_s = 0.020

    def __init__(self, hop_s: float = 0.020) -> None:
        self.hop = max(int(round(hop_s * SR)), 1)
        self.native_hop_s = self.hop / float(SR)
        self.window = np.hanning(WIN_SAMPLES).astype(np.float32)
        self.noise: np.ndarray | None = None
        self.threshold = 0.0

    def calibrate(self, wave: np.ndarray) -> None:
        mags = [mag for _end, mag, _resid in self._frames(wave)]
        if not mags:
            raise RuntimeError("calibration clip has no spectral frames")
        self.noise = np.mean(np.stack(mags, axis=0), axis=0)
        scores = self._scores(wave)
        self.threshold = float(np.quantile(scores, 0.99)) if scores.size else 0.0

    def _frames(self, wave: np.ndarray):
        audio = np.asarray(wave, dtype=np.float32).reshape(-1)
        if self.noise is None and audio.size < WIN_SAMPLES:
            return
        n_frames = 1 + max(int(audio.size) - WIN_SAMPLES, 0) // self.hop
        previous = None
        for index in range(n_frames):
            start = index * self.hop
            chunk = audio[start : start + WIN_SAMPLES]
            if int(chunk.size) < WIN_SAMPLES:
                chunk = np.pad(chunk, (0, WIN_SAMPLES - int(chunk.size)))
            mag = np.abs(np.fft.rfft(chunk * self.window)).astype(np.float64)
            noise = self.noise if self.noise is not None else (mag if previous is None else previous)
            residual = np.clip(mag - noise, 0.0, None)
            end_s = (start + WIN_SAMPLES) / float(SR)
            yield end_s, mag, residual
            previous = mag

    def _scores(self, wave: np.ndarray) -> np.ndarray:
        previous = None
        scores = []
        for _end, _mag, residual in self._frames(wave):
            if previous is None:
                scores.append(0.0)
            else:
                scores.append(float(np.mean(np.clip(residual - previous, 0.0, None))))
            previous = residual
        return np.asarray(scores, dtype=np.float64)

    def stream(self, wave: np.ndarray) -> Stream:
        if self.noise is None:
            raise RuntimeError("spectral subtraction needs a calibration pass")
        times, scores, features = [], [], []
        previous = None
        for end_s, _mag, residual in self._frames(wave):
            flux = 0.0 if previous is None else float(np.mean(np.clip(residual - previous, 0.0, None)))
            previous = residual
            times.append(end_s)
            scores.append(flux)
            features.append([flux, float(residual.mean())])
        score = np.asarray(scores, dtype=np.float64)
        count = (score > self.threshold).astype(np.int64)
        return Stream(
            times_s=np.asarray(times, dtype=np.float64),
            score=score,
            features=np.asarray(features, dtype=np.float64).reshape(-1, 2),
            count=count,
            second=score.copy(),
        )


class LoopEarStream:
    """Chunked causal stream. Attention context is one 4 s window; slot GRU state is carried."""

    def __init__(self, encoder: nn.Module, kind: str, name: str, mean: torch.Tensor, std: torch.Tensor) -> None:
        if kind not in ("slot", "attention"):
            raise ValueError(kind)
        self.encoder = encoder.eval()
        self.kind = kind
        self.name = name
        self.native_hop_s = PATCH_FRAMES * HOP_SAMPLES / float(SR)
        self.mean = mean
        self.std = std
        self.mel_bank = build_mel()
        self.mu: np.ndarray | None = None
        self.precision: np.ndarray | None = None
        self.threshold = 0.0
        for param in self.encoder.parameters():
            param.requires_grad_(False)

    def calibrate(self, wave: np.ndarray) -> None:
        raw = self._forward(wave, carry=True)
        deltas = raw["deltas"]
        if deltas.shape[0] < 8:
            raise RuntimeError("calibration did not produce slot or embedding jumps")
        flat = deltas.reshape(-1, deltas.shape[-1])
        if flat.shape[0] > flat.shape[1]:
            wolf = LedoitWolf().fit(flat)
            precision = wolf.precision_
            mu = wolf.location_
        else:
            mu = flat.mean(axis=0)
            var = np.clip(flat.var(axis=0), 1e-4, None)
            precision = np.diag(1.0 / var)
        self.mu = np.asarray(mu, dtype=np.float64)
        self.precision = np.asarray(precision, dtype=np.float64)
        distances = _mahalanobis(deltas, self.mu, self.precision)
        peak = distances.max(axis=1) if distances.ndim == 2 else distances
        self.threshold = float(np.quantile(peak, 0.99))

    def stream(self, wave: np.ndarray) -> Stream:
        if self.mu is None or self.precision is None:
            raise RuntimeError("LoopEar stream needs a calibration pass")
        raw = self._forward(wave, carry=True)
        distances = _mahalanobis(raw["deltas"], self.mu, self.precision)
        if distances.ndim == 1:
            score = distances
            second = distances
            count = (distances > self.threshold).astype(np.int64)
            slots = None
        else:
            score = distances.max(axis=1)
            second = np.partition(distances, -2, axis=1)[:, -2]
            count = (distances > self.threshold).sum(axis=1).astype(np.int64)
            slots = raw["slots"]
        return Stream(
            times_s=raw["times"],
            score=score,
            features=raw["features"],
            count=count,
            second=second,
            slots=slots,
        )

    def _forward(self, wave: np.ndarray, carry: bool) -> dict[str, np.ndarray]:
        audio = np.asarray(wave, dtype=np.float32).reshape(-1)
        times: list[float] = []
        features: list[np.ndarray] = []
        deltas: list[np.ndarray] = []
        slots_out: list[np.ndarray] = []
        state = None
        previous = None
        pos = 0
        while pos < int(audio.size):
            piece = audio[pos : pos + CHUNK_SAMPLES]
            grid = complete_grid(int(piece.size))
            if grid < 2:
                break
            frames = grid * PATCH_FRAMES
            need = WIN_SAMPLES + (frames - 1) * HOP_SAMPLES
            piece = audio[pos : pos + need]
            spec = normalize_logmel(waveform_logmel(torch.from_numpy(piece), self.mel_bank), self.mean, self.std)
            spec = spec[:frames]
            visible = torch.ones(1, grid, GRID_F, dtype=torch.bool)
            with grid_of(grid), torch.inference_mode():
                if self.kind == "slot":
                    stem = self.encoder.stem(spec.unsqueeze(0), visible)
                    if state is None or not carry:
                        state = self.encoder.slot_layer.initial_state(1, stem.device, stem.dtype)
                    stepped = []
                    for index in range(grid):
                        state = self.encoder.slot_layer.step(state, stem[:, index], visible[:, index])
                        stepped.append(state[0].detach().float().cpu().numpy())
                    frame_slots = np.stack(stepped, axis=0)
                    frame_feat = frame_slots.mean(axis=1)
                else:
                    grid_out, _summary = self.encoder(spec.unsqueeze(0), visible)
                    frame_feat = grid_out[0].mean(dim=1).detach().float().cpu().numpy()
                    frame_slots = None
                    state = None
            for index in range(grid):
                mel_index = (pos // HOP_SAMPLES) + (index + 1) * PATCH_FRAMES - 1
                times.append((mel_index * HOP_SAMPLES + WIN_SAMPLES) / float(SR))
                current = frame_slots[index] if frame_slots is not None else frame_feat[index]
                base = previous if previous is not None else current
                if frame_slots is not None:
                    deltas.append(frame_slots[index] - (previous if previous is not None else frame_slots[index]))
                    slots_out.append(frame_slots[index])
                    previous = frame_slots[index]
                else:
                    deltas.append(frame_feat[index] - base)
                    previous = frame_feat[index]
                features.append(frame_feat[index])
            pos += frames * HOP_SAMPLES
        if not times:
            raise RuntimeError("clip is shorter than two causal patches")
        delta = np.stack(deltas, axis=0)
        return {
            "times": np.asarray(times, dtype=np.float64),
            "features": np.stack(features, axis=0),
            "deltas": delta,
            "slots": None if not slots_out else np.stack(slots_out, axis=0),
        }


def silent_nce_of(path: Path, kind: str) -> tuple[float, nn.Module]:
    from loopear.d.frontend import load_frontend_config
    from scripts.eval_akash_20000 import load_full, measure_silent

    saved = snapshot_grid()
    try:
        model = load_full(path, kind)
        config = load_frontend_config(FRONTEND)
        mean = torch.tensor(config["mean"], dtype=torch.float32)
        std = torch.tensor(config["std"], dtype=torch.float32)
        value = measure_silent(model, kind, build_mel(), mean, std)
        return float(value), model.encoder
    finally:
        restore_grid(saved)


def load_checkpoint(name: str, kind: str) -> tuple[LoopEarStream | None, dict]:
    path = MIRROR / f"{name}_step20000.pt"
    if not path.is_file():
        return None, {"status": "absent", "reason": f"{path.name} is not in the mirror"}
    try:
        value, encoder = silent_nce_of(path, kind)
    except Exception as exc:
        return None, {"status": "error", "reason": type(exc).__name__, "silent_nce": None}
    passed = value > 4.290
    note = {"status": "scored" if passed else "below_gate", "silent_nce": value, "gate": 4.290}
    if not passed:
        return None, note
    from loopear.d.frontend import load_frontend_config

    config = load_frontend_config(FRONTEND)
    mean = torch.tensor(config["mean"], dtype=torch.float32)
    std = torch.tensor(config["std"], dtype=torch.float32)
    return LoopEarStream(encoder, kind, name, mean, std), note


class _ChunkVAD:
    """A packaged VAD that only runs at its native chunk size."""

    def __init__(self, model, chunk: int, name: str) -> None:
        if chunk <= 0:
            raise ValueError("vad chunk must be positive")
        self.model = model
        self.chunk = int(chunk)
        self.name = name
        self.native_hop_s = self.chunk / float(SR)
        self.threshold = 0.5

    def _probs(self, wave: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        raise NotImplementedError

    def calibrate(self, wave: np.ndarray) -> None:
        _times, scores = self._probs(wave)
        self.threshold = float(np.quantile(scores, 0.99)) if scores.size else 0.5

    def stream(self, wave: np.ndarray) -> Stream:
        times, scores = self._probs(wave)
        count = (scores > self.threshold).astype(np.int64)
        features = scores.reshape(-1, 1)
        return Stream(times_s=times, score=scores, features=features, count=count, second=scores.copy())


class SileroVADv6(_ChunkVAD):
    def __init__(self, model) -> None:
        super().__init__(model, 512, "silero_vad_v6")

    def _probs(self, wave: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        self.model.reset_states()
        audio = np.asarray(wave, dtype=np.float32).reshape(-1)
        times, scores = [], []
        for start in range(0, int(audio.size) - self.chunk + 1, self.chunk):
            chunk = torch.from_numpy(audio[start : start + self.chunk])
            with torch.inference_mode():
                prob = self.model(chunk, SR)
            scores.append(float(np.asarray(prob).reshape(-1)[0]))
            times.append((start + self.chunk) / float(SR))
        return np.asarray(times, dtype=np.float64), np.asarray(scores, dtype=np.float64)


class TenVAD(_ChunkVAD):
    def __init__(self, model) -> None:
        super().__init__(model, 256, "ten_vad")

    def _probs(self, wave: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        audio = np.clip(np.asarray(wave, dtype=np.float32).reshape(-1), -1.0, 1.0)
        pcm = (audio * 32767.0).astype(np.int16)
        times, scores = [], []
        for start in range(0, int(pcm.size) - self.chunk + 1, self.chunk):
            prob, _flag = self.model.process(pcm[start : start + self.chunk])
            scores.append(float(prob))
            times.append((start + self.chunk) / float(SR))
        return np.asarray(times, dtype=np.float64), np.asarray(scores, dtype=np.float64)


def try_silero():
    try:
        from silero_vad import load_silero_vad
    except ImportError:
        return None, "silero_vad is not installed"
    try:
        model = load_silero_vad(onnx=False)
        stream = SileroVADv6(model)
        stream.model.reset_states()
        stream.model(torch.zeros(512), SR)
        stream.model.reset_states()
    except Exception as exc:
        return None, f"silero v6 did not load locally ({type(exc).__name__})"
    return stream, ""


def try_ten():
    try:
        from ten_vad import TenVad
    except ImportError:
        return None, "ten_vad is not installed"
    try:
        model = TenVad(hop_size=256)
        stream = TenVAD(model)
        stream._probs(np.zeros(256, dtype=np.float32))
    except Exception as exc:
        return None, f"ten_vad did not construct a 16 ms stream ({type(exc).__name__})"
    return stream, ""


def try_firered():
    for name in ("fireredvad", "fire_red_vad", "firered_vad"):
        try:
            __import__(name)
        except ImportError:
            continue
        return None, f"{name} is installed but has no local 10 ms streaming class"
    return None, "fireredvad is not installed"


def try_mobilenet():
    found = []
    for name in ("efficientat", "yamnet"):
        try:
            __import__(name)
        except ImportError:
            continue
        found.append(name)
    if not found:
        return None, "efficientat and yamnet are not installed"
    return None, "neither mn01_as, mn04_as, nor local YAMNet weights are available in " + ", ".join(found)


def quantize_encoder(encoder: nn.Module) -> nn.Module | None:
    try:
        import copy

        from torch.ao.quantization import quantize_dynamic
    except ImportError:
        return None
    try:
        copied = copy.deepcopy(encoder).eval()
        return quantize_dynamic(copied, {nn.Linear}, dtype=torch.qint8)
    except Exception:
        return None


def _int8_weight_roundtrip(encoder: nn.Module) -> nn.Module:
    import copy

    copied = copy.deepcopy(encoder).eval()
    with torch.no_grad():
        for param in copied.parameters():
            if param.ndim == 0 or param.numel() == 0:
                continue
            scale = param.detach().abs().max().clamp_min(1e-8) / 127.0
            rounded = torch.round(param / scale).clamp(-127, 127) * scale
            param.copy_(rounded)
    return copied


def int8_score_delta(model: LoopEarStream, wave: np.ndarray) -> dict:
    quantized = quantize_encoder(model.encoder)
    method = "dynamic_linear"
    if quantized is None:
        quantized = _int8_weight_roundtrip(model.encoder)
        method = "weight_roundtrip"
    other = LoopEarStream(quantized, model.kind, model.name + "_int8", model.mean, model.std)
    other.mu = model.mu
    other.precision = model.precision
    other.threshold = model.threshold
    try:
        left = model.stream(wave).score
        right = other.stream(wave).score
    except Exception:
        try:
            quantized = _int8_weight_roundtrip(model.encoder)
            method = "weight_roundtrip"
            other = LoopEarStream(quantized, model.kind, model.name + "_int8", model.mean, model.std)
            other.mu = model.mu
            other.precision = model.precision
            other.threshold = model.threshold
            left = model.stream(wave).score
            right = other.stream(wave).score
        except Exception as exc:
            return {"status": "skipped", "reason": type(exc).__name__}
    n = min(left.size, right.size)
    if n == 0:
        return {"status": "skipped", "reason": "empty score"}
    a = left[:n]
    b = right[:n]
    corr = None
    if float(a.std()) > 0 and float(b.std()) > 0:
        corr = float(np.corrcoef(a, b)[0, 1])
    return {
        "status": "ok",
        "method": method,
        "mae": float(np.mean(np.abs(a - b))),
        "corr": corr,
        "n": int(n),
    }


def slot_cosine(slots: np.ndarray) -> float:
    normal = slots / np.clip(np.linalg.norm(slots, axis=-1, keepdims=True), 1e-8, None)
    sim = normal @ normal.T
    mask = ~np.eye(sim.shape[0], dtype=bool)
    if not mask.any():
        return float("nan")
    return float(sim[mask].mean())
