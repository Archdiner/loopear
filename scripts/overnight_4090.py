import gc
import json
import math
import os
import time
from concurrent.futures import ThreadPoolExecutor
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable

import numpy as np
import pyarrow.parquet as pq
import soundfile as sf
import torch
import torch.nn.functional as F
from huggingface_hub import hf_hub_download
from torch import nn
from torch.utils.data import DataLoader, Dataset

from loopear.d.budget import MATCHED_STEPS, SAVE_EVERY
from loopear.d.causal import (
    CausalLoopEarD,
    CausalLoopEarDEncoder,
    causal_step_loss,
    frequency_pool,
    l2_normalize,
    make_order_negative,
    mix_at_snr,
    time_valid_from_frames,
    visible_from_frames,
)
from loopear.d.convglu import ConvGLUStem
from loopear.d.four_second import CROP_SAMPLES, N_FRAMES, PAD_FRAMES, RAW_FRAMES, apply_four_second_grid
from loopear.d.frontend import (
    build_mel,
    frame_count,
    load_frontend_config,
    normalize_logmel,
    waveform_logmel,
)
from loopear.d.fsd import assert_train_rows, audio_path, items_for, load_manifest, sha256_of_ids
from loopear.d.loop import set_lr
from loopear.d.slot import (
    BackgroundSlotLayer,
    CausalSlotLayer,
    SlotEncoder,
    SlotLoopEar,
    mix_selected_waveforms,
    mix_selection,
    slot_diversity_stats,
    slot_step_loss,
)
from loopear.d import spec as spec_mod
from loopear.d.spec import (
    GRAD_CLIP,
    H20_SECONDS,
    LR,
    N_MELS,
    REPACK_REPO,
    REPACK_REVISION,
    SEED,
    SR,
    WEIGHT_DECAY,
    ema_at,
    lr_at,
)
from loopear.losses import set_seed


ROOT = Path(__file__).resolve().parent.parent
MANIFEST = ROOT / "data" / "manifests" / "fsd50k_loopear_d.json"
FRONTEND = ROOT / "data" / "manifests" / "loopear_d_frontend.json"
AUDIO_ROOT = ROOT / "data" / "raw" / "fsd50k"
H20_ID_SHA = "13c22b307322c88c09710b953c706b9432f800c21ff90bed834bd4eed82bf017"
STEPS = int(os.environ.get("LOOPEAR_STEPS", str(MATCHED_STEPS)))
SAVE_EVERY_STEPS = int(os.environ.get("LOOPEAR_SAVE_EVERY", str(SAVE_EVERY)))
WORKERS = 0
HOST_MEM_CEILING = 7_000_000_000
GPU_MEM_CEILING = 24_300 * 1024 * 1024


def host_bytes() -> int:
    return int(Path("/sys/fs/cgroup/memory.current").read_text(encoding="utf-8").strip())


def write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def note_progress(name: str, finished: int, loss: Any, finite: bool) -> None:
    payload = {
        "dseq": os.environ.get("LOOPEAR_DSEQ", ""),
        "finite": bool(finite),
        "loss": None if loss is None else float(loss),
        "name": name,
        "step": int(finished),
        "utc": datetime.now(timezone.utc).isoformat(),
    }
    write_json(ROOT / "results" / "heartbeat.json", payload)
    if finished == 1 or finished % 10 == 0:
        path = ROOT / "results" / "heartbeat.jsonl"
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(payload, sort_keys=True) + "\n")


def mixture_batch(
    waves: torch.Tensor,
    frame_valid: torch.Tensor,
    generator: torch.Generator,
    mel_bank: nn.Module,
    mean: torch.Tensor,
    std: torch.Tensor,
    force: bool,
) -> tuple[torch.Tensor | None, torch.Tensor | None, torch.Tensor | None, torch.Tensor | None]:
    rows, partners = mix_selection(int(waves.shape[0]), generator)
    if force and int(rows.numel()) == 0 and int(waves.shape[0]) >= 2:
        rows = torch.zeros(1, dtype=torch.long)
        partners = torch.ones(1, dtype=torch.long)
    if int(rows.numel()) == 0:
        return None, None, None, None
    mixed, _scale, _snr = mix_selected_waveforms(waves, rows, partners, generator)
    mix_valid = frame_valid[rows] | frame_valid[partners]
    mix_mel = mels_from_waves(mixed, mix_valid, mel_bank, mean, std)
    return mix_mel, mix_valid, rows, partners


def mels_from_waves(
    waves: torch.Tensor,
    frame_valid: torch.Tensor,
    mel_bank: nn.Module,
    mean: torch.Tensor,
    std: torch.Tensor,
) -> torch.Tensor:
    with torch.no_grad():
        if int(waves.shape[0]) == 0:
            return waves.new_zeros((0, int(frame_valid.shape[1]), int(mean.shape[0])))
        spec = waveform_logmel(waves.contiguous(), mel_bank)
        if spec.ndim == 2:
            spec = spec.unsqueeze(0)
        width = int(frame_valid.shape[1])
        if int(spec.shape[1]) < width:
            spec = F.pad(spec, (0, 0, 0, width - int(spec.shape[1])))
        elif int(spec.shape[1]) > width:
            spec = spec[:, :width]
        spec = normalize_logmel(spec, mean, std)
        return spec * frame_valid.to(dtype=spec.dtype).unsqueeze(-1)


def load_crop(path: Path, generator: torch.Generator) -> tuple[torch.Tensor, torch.Tensor]:
    info = sf.info(str(path))
    if int(info.samplerate) != SR:
        raise AssertionError(f"unexpected sample rate {info.samplerate} at {path}")
    total = int(info.frames)
    take = min(total, CROP_SAMPLES)
    if total > CROP_SAMPLES:
        start = int(torch.randint(0, total - CROP_SAMPLES + 1, (1,), generator=generator).item())
    else:
        start = 0
    wav, sr = sf.read(str(path), start=start, frames=take, dtype="float32", always_2d=True)
    if int(sr) != SR:
        raise AssertionError(f"unexpected sample rate {sr} at {path}")
    mono = wav.mean(axis=1) if wav.shape[1] != 1 else wav[:, 0]
    wave = torch.zeros(CROP_SAMPLES, dtype=torch.float32)
    copied = np.ascontiguousarray(mono, dtype=np.float32)
    wave[: int(copied.shape[0])] = torch.from_numpy(copied)
    heard = min(frame_count(int(copied.shape[0])), RAW_FRAMES)
    valid = torch.zeros(N_FRAMES, dtype=torch.bool)
    if heard > 0:
        valid[:heard] = True
    if int(valid.view(-1, 4).all(dim=-1).sum()) < 1:
        raise RuntimeError(f"crop has no visible patch: {path}")
    return wave, valid


class CropDataset(Dataset):
    def __init__(self, rows: list[dict[str, Any]], root: Path, seed: int) -> None:
        self.rows = rows
        self.root = root
        self.seed = int(seed)
        self.generator = torch.Generator().manual_seed(self.seed + 17)
        self._draw = 0
        self._pool: ThreadPoolExecutor | None = None

    def __len__(self) -> int:
        return len(self.rows)

    def __getstate__(self) -> dict[str, Any]:
        state = self.__dict__.copy()
        state["_pool"] = None
        return state

    def __getitem__(self, index: int) -> tuple[torch.Tensor, torch.Tensor]:
        path = audio_path(self.root, self.rows[int(index)])
        return load_crop(path, self.generator)

    def _load_indexed(self, item: tuple[int, int]) -> tuple[torch.Tensor, torch.Tensor]:
        index, nonce = item
        path = audio_path(self.root, self.rows[int(index)])
        generator = torch.Generator()
        generator.manual_seed((self.seed + 17 + int(nonce) * 1_000_003 + int(index)) % (2**63 - 1))
        return load_crop(path, generator)

    def __getitems__(self, indices: list[int]) -> list[tuple[torch.Tensor, torch.Tensor]]:
        threads = int(os.environ.get("LOOPEAR_LOAD_THREADS", "0") or "0")
        if threads <= 1:
            return [self.__getitem__(int(index)) for index in indices]
        pairs: list[tuple[int, int]] = []
        for index in indices:
            self._draw += 1
            pairs.append((int(index), self._draw))
        if self._pool is None:
            self._pool = ThreadPoolExecutor(max_workers=threads)
        return list(self._pool.map(self._load_indexed, pairs))


class IndexBatchSampler:
    def __init__(self, n_items: int, batch: int, steps: int, seed: int, skip: int = 0) -> None:
        if n_items < batch:
            raise ValueError(f"dataset {n_items} is smaller than batch {batch}")
        if int(skip) < 0 or int(skip) > int(steps):
            raise ValueError(f"skip {skip} is outside 0..{steps}")
        self.n_items = int(n_items)
        self.batch = int(batch)
        self.steps = int(steps)
        self.skip = int(skip)
        self.generator = torch.Generator().manual_seed(int(seed))

    def __iter__(self):
        order: list[int] = []
        cursor = 0
        for index in range(self.steps):
            if cursor + self.batch > len(order):
                order = torch.randperm(self.n_items, generator=self.generator).tolist()
                cursor = 0
            chosen = order[cursor : cursor + self.batch]
            cursor += self.batch
            if index < self.skip:
                continue
            yield chosen

    def __len__(self) -> int:
        return self.steps - self.skip


def collate(rows: list[tuple[torch.Tensor, torch.Tensor]]) -> tuple[torch.Tensor, torch.Tensor]:
    waves = torch.stack([row[0] for row in rows], dim=0)
    valid = torch.stack([row[1] for row in rows], dim=0)
    return waves, valid


def cpu_allowance() -> int:
    path = Path("/sys/fs/cgroup/cpu.max")
    try:
        quota, period = path.read_text(encoding="utf-8").split()
    except OSError:
        return 1
    if quota == "max":
        return max(1, os.cpu_count() or 1)
    return max(1, int(int(quota) / int(period)))


def memory_allowance() -> int:
    path = Path("/sys/fs/cgroup/memory.max")
    try:
        text = path.read_text(encoding="utf-8").strip()
    except OSError:
        return 0
    if text == "max":
        return 0
    return int(text)


def shm_bytes() -> int:
    try:
        info = os.statvfs("/dev/shm")
    except OSError:
        return 0
    return int(info.f_frsize) * int(info.f_blocks)


def resolve_workers() -> int:
    if "LOOPEAR_WORKERS" in os.environ:
        return max(0, int(os.environ["LOOPEAR_WORKERS"]))
    if shm_bytes() < 256 * 1024 * 1024:
        return 0
    cpus = cpu_allowance()
    if cpus <= 1:
        return 0
    memory = memory_allowance()
    if 0 < memory <= 8 * 1024**3:
        return min(2, cpus - 1)
    return min(3, cpus - 1)


def make_loader(rows: list[dict[str, Any]], batch: int, steps: int, seed: int, workers: int, skip: int = 0) -> DataLoader:
    worker_count = int(workers)
    kwargs: dict[str, Any] = {}
    if worker_count > 0:
        torch.multiprocessing.set_sharing_strategy("file_system")
        kwargs["prefetch_factor"] = 2
        kwargs["persistent_workers"] = True
    return DataLoader(
        CropDataset(rows, AUDIO_ROOT, seed),
        batch_sampler=IndexBatchSampler(len(rows), batch, steps, seed, skip),
        num_workers=worker_count,
        pin_memory=False,
        collate_fn=collate,
        **kwargs,
    )


def step_fits(batch: int) -> bool:
    model = CausalLoopEarD(separation=False).cuda()
    opt = torch.optim.AdamW(model.student_parameters(), lr=LR, weight_decay=WEIGHT_DECAY, betas=(0.9, 0.999))
    mel = torch.randn(batch, N_FRAMES, N_MELS, device="cuda")
    valid = torch.ones(batch, N_FRAMES, dtype=torch.bool, device="cuda")
    valid[:, -PAD_FRAMES:] = False
    try:
        model.train()
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            out = causal_step_loss(model, mel, valid)
        if not bool(torch.isfinite(out["loss"])):
            return False
        opt.zero_grad(set_to_none=True)
        out["loss"].backward()
        opt.step()
        torch.cuda.synchronize()
        gpu = int(torch.cuda.max_memory_allocated())
        host = host_bytes()
        ok = host < HOST_MEM_CEILING and gpu < GPU_MEM_CEILING
        print(json.dumps({"probe_batch": batch, "ok": ok, "gpu_bytes": gpu, "host_bytes": host}), flush=True)
        return ok
    except RuntimeError as exc:
        if "out of memory" not in str(exc).lower():
            raise
        print(json.dumps({"probe_batch": batch, "ok": False, "error": "oom"}), flush=True)
        return False
    finally:
        del model, opt, mel, valid
        gc.collect()
        torch.cuda.empty_cache()


def choose_batch(mel_bank: nn.Module, mean: torch.Tensor, std: torch.Tensor) -> int:
    for batch in (256, 128, 64, 32):
        if step_fits(batch) and slot_step_fits(batch, mel_bank, mean, std):
            print(json.dumps({"chosen_batch": batch}), flush=True)
            return batch
    raise RuntimeError("no batch from 32 through 256 fit in this box")


def slot_step_fits(batch: int, mel_bank: nn.Module, mean: torch.Tensor, std: torch.Tensor) -> bool:
    model = slot_builder().cuda()
    opt = torch.optim.AdamW(model.student_parameters(), lr=LR, weight_decay=WEIGHT_DECAY, betas=(0.9, 0.999))
    waves = torch.randn(batch, CROP_SAMPLES, device="cuda")
    frame_valid = torch.ones(batch, N_FRAMES, dtype=torch.bool, device="cuda")
    frame_valid[:, -PAD_FRAMES:] = False
    mix_gen = torch.Generator().manual_seed(SEED + 7)
    try:
        mel = mels_from_waves(waves, frame_valid, mel_bank, mean, std)
        mix_mel, mix_valid, mix_rows, mix_partners = mixture_batch(waves, frame_valid, mix_gen, mel_bank, mean, std, True)
        model.train()
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            out = slot_step_loss(
                model,
                mel,
                frame_valid,
                step=0,
                mix_mel=mix_mel,
                mix_frame_valid=mix_valid,
                mix_rows=mix_rows,
                mix_partners=mix_partners,
            )
        if not bool(torch.isfinite(out["loss"])):
            return False
        opt.zero_grad(set_to_none=True)
        out["loss"].backward()
        opt.step()
        torch.cuda.synchronize()
        gpu = int(torch.cuda.max_memory_allocated())
        host = host_bytes()
        ok = host < HOST_MEM_CEILING and gpu < GPU_MEM_CEILING
        print(json.dumps({"probe_slot_batch": batch, "ok": ok, "gpu_bytes": gpu, "host_bytes": host}), flush=True)
        return ok
    except RuntimeError as exc:
        if "out of memory" not in str(exc).lower():
            raise
        print(json.dumps({"probe_slot_batch": batch, "ok": False, "error": "oom"}), flush=True)
        return False
    finally:
        del model, opt, waves, frame_valid
        gc.collect()
        torch.cuda.empty_cache()


def extract_h20(rows: list[dict[str, Any]]) -> None:
    grouped: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        grouped[str(row["shard"])].append(row)
    written = 0
    reused = 0
    for shard, members in sorted(grouped.items()):
        by_group: dict[int, list[dict[str, Any]]] = defaultdict(list)
        for row in members:
            by_group[int(row["row_group"])].append(row)
        local = Path(
            hf_hub_download(
                REPACK_REPO,
                shard,
                repo_type="dataset",
                revision=REPACK_REVISION,
            )
        )
        parquet = pq.ParquetFile(local)
        for group, group_rows in by_group.items():
            table = parquet.read_row_group(int(group), columns=["freesound_id", "audio"])
            blob_of = {
                int(fid): audio
                for fid, audio in zip(
                    table.column("freesound_id").to_pylist(),
                    table.column("audio").to_pylist(),
                )
            }
            for row in group_rows:
                dest = audio_path(AUDIO_ROOT, row)
                dest.parent.mkdir(parents=True, exist_ok=True)
                if dest.exists():
                    reused += 1
                    continue
                audio = blob_of[int(row["freesound_id"])]
                blob = audio["bytes"] if isinstance(audio, dict) else audio
                if not isinstance(blob, (bytes, bytearray)):
                    raise TypeError(f"audio payload for {row['freesound_id']} is {type(blob)}")
                dest.write_bytes(blob)
                info = sf.info(str(dest))
                if int(info.samplerate) != SR or int(info.channels) != 1:
                    raise AssertionError(f"{dest} is sr={info.samplerate} ch={info.channels}")
                written += 1
            del table, blob_of
        del parquet
        blob = local.resolve()
        local.unlink(missing_ok=True)
        if blob != local and blob.exists():
            blob.unlink()
        print(
            json.dumps({"shard": shard, "written": written, "reused": reused, "host_bytes": host_bytes()}),
            flush=True,
        )
        gc.collect()


def record_of(out: dict[str, torch.Tensor], step: int, lr: float, ema: float, grad_norm: float) -> dict[str, float | int]:
    row: dict[str, float | int] = {
        "step": int(step),
        "lr": float(lr),
        "ema": float(ema),
        "grad_norm": float(grad_norm),
    }
    for key, value in out.items():
        if torch.is_tensor(value) and value.ndim == 0:
            row[key] = float(value.detach().float().cpu())
    return row


def save_torch(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(payload, path)


def copy_attention_stem(stem: nn.Module, state: dict[str, torch.Tensor]) -> None:
    stem.patch.load_state_dict({"weight": state["patch.weight"], "bias": state["patch.bias"]})
    with torch.no_grad():
        stem.pos_freq.copy_(state["pos_freq"])
        stem.norm.weight.copy_(state["norm.weight"])
        stem.norm.bias.copy_(state["norm.bias"])
    for index, block in enumerate(stem.blocks):
        prefix = f"blocks.{index}."
        sub = {key[len(prefix) :]: value for key, value in state.items() if key.startswith(prefix)}
        if not sub:
            raise KeyError(f"attention checkpoint has no {prefix}")
        block.load_state_dict(sub)


def resume_step_for(name: str) -> int:
    if os.environ.get("LOOPEAR_RESUME_NAME") != name:
        return 0
    return int(os.environ.get("LOOPEAR_RESUME_STEP", "0") or "0")


def plain_encoder_state(module: nn.Module) -> dict[str, torch.Tensor]:
    raw = module._orig_mod if hasattr(module, "_orig_mod") else module
    return {key: value.detach().cpu() for key, value in raw.state_dict().items()}


def loadable_encoder_state(state: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
    if any(key.startswith("_orig_mod.") for key in state):
        return {key.removeprefix("_orig_mod."): value for key, value in state.items()}
    return state


def load_resume_encoder(model: nn.Module, name: str, step: int) -> None:
    path = ROOT / "checkpoints" / f"{name}_step{step}.pt"
    if not path.exists():
        raise SystemExit(f"missing resume checkpoint {path.name}")
    blob = torch.load(path, map_location="cpu", weights_only=False)
    if int(blob.get("step", -1)) != int(step) or blob.get("name") != name:
        raise SystemExit(f"resume checkpoint is {blob.get('name')} step {blob.get('step')}")
    model.encoder.load_state_dict(loadable_encoder_state(blob["encoder"]))
    model.reset_teacher()
    print(
        json.dumps(
            {
                "resume": name,
                "step": int(step),
                "encoder": True,
                "optimizer": "fresh",
                "teacher": "copied from the loaded encoder",
                "predictor": "fresh",
                "crops": "new draws from seed 42",
            }
        ),
        flush=True,
    )


def trim_log(path: Path, resume_step: int) -> None:
    if resume_step <= 0 or not path.exists():
        return
    kept: list[str] = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        try:
            row = json.loads(line)
        except json.JSONDecodeError:
            continue
        if int(row.get("step", -1)) < int(resume_step):
            kept.append(line)
    path.write_text(("\n".join(kept) + "\n") if kept else "", encoding="utf-8")


def train_run(
    name: str,
    rows: list[dict[str, Any]],
    batch: int,
    workers: int,
    mel_bank: nn.Module,
    mean: torch.Tensor,
    std: torch.Tensor,
    build: Callable[[], nn.Module],
    loss_fn: Callable[..., dict[str, torch.Tensor]],
    use_mix: bool,
    warm_state: dict[str, torch.Tensor] | None,
) -> dict[str, Any]:
    set_seed(SEED)
    model = build().cuda()
    if warm_state is not None:
        copy_attention_stem(model.encoder.stem, warm_state)
        model.reset_teacher()
    resume_step = resume_step_for(name)
    if resume_step:
        load_resume_encoder(model, name, resume_step)
    if os.environ.get("LOOPEAR_COMPILE") == "1" and use_mix:
        model.encoder = torch.compile(model.encoder)
    opt = torch.optim.AdamW(model.student_parameters(), lr=float(spec_mod.LR), weight_decay=WEIGHT_DECAY, betas=(0.9, 0.999))
    mix_gen = torch.Generator().manual_seed(SEED + 404)
    loader = make_loader(rows, batch, STEPS, SEED, workers, resume_step)
    log_path = ROOT / "results" / f"{name}.jsonl"
    log_path.parent.mkdir(parents=True, exist_ok=True)
    if resume_step:
        trim_log(log_path, resume_step)
    step50: dict[str, Any] | None = None
    aborted = False
    wall0 = time.perf_counter()
    completed = resume_step
    with log_path.open("a" if resume_step else "w", encoding="utf-8") as handle:
        for offset, (waves, frame_valid) in enumerate(loader):
            step = resume_step + offset
            waves = waves.cuda()
            frame_valid = frame_valid.cuda()
            mel = mels_from_waves(waves, frame_valid, mel_bank, mean, std)
            mix_mel = None
            mix_valid = None
            mix_rows = None
            mix_partners = None
            if use_mix:
                mix_rows, mix_partners = mix_selection(int(waves.shape[0]), mix_gen)
                if int(mix_rows.numel()) > 0:
                    mixed, _scale, _snr = mix_selected_waveforms(waves, mix_rows, mix_partners, mix_gen)
                    mix_valid = frame_valid[mix_rows] | frame_valid[mix_partners]
                    mix_mel = mels_from_waves(mixed, mix_valid, mel_bank, mean, std)
            model.train()
            lr = lr_at(step, STEPS)
            set_lr(opt, lr)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                if use_mix:
                    out = loss_fn(
                        model,
                        mel,
                        frame_valid,
                        step=step,
                        mix_mel=mix_mel,
                        mix_frame_valid=mix_valid,
                        mix_rows=mix_rows if mix_mel is not None else None,
                        mix_partners=mix_partners if mix_mel is not None else None,
                    )
                else:
                    out = loss_fn(model, mel, frame_valid)
            finite = bool(torch.isfinite(out["loss"]).all())
            grad_norm = 0.0
            if finite:
                opt.zero_grad(set_to_none=True)
                out["loss"].backward()
                grad_norm = float(torch.nn.utils.clip_grad_norm_(model.student_parameters(), GRAD_CLIP))
                opt.step()
                momentum = ema_at(step, STEPS)
                model.ema_update(momentum)
            else:
                momentum = ema_at(step, STEPS)
                opt.zero_grad(set_to_none=True)
            finished = step + 1
            completed = finished
            row = record_of(out, step, lr, momentum, grad_norm)
            row["finite"] = int(finite)
            row["batch"] = int(batch)
            row["workers"] = int(workers)
            handle.write(json.dumps(row, sort_keys=True) + "\n")
            handle.flush()
            note_progress(name, finished, row.get("loss"), finite)
            if finished % 10 == 0 or finished == 1 or finished == 50 or not finite:
                print(
                    f"{name} step {finished} loss {row.get('loss')} finite {finite} batch {batch}",
                    flush=True,
                )
            if finished == 50:
                step50 = {
                    "name": name,
                    "finished": 50,
                    "batch": int(batch),
                    "workers": int(workers),
                    "finite": bool(finite),
                    "loss": row.get("loss"),
                    "record": row,
                    "wall_s": time.perf_counter() - wall0,
                }
                write_json(ROOT / "results" / f"{name}_step50.json", step50)
                if name == "run1_ctrl_256":
                    write_json(ROOT / "results" / "run1_step50_ready.json", step50)
                if not finite:
                    aborted = True
                    print(json.dumps({"abort": name, "reason": "step 50 is non-finite", "batch": batch}), flush=True)
                    break
            if finite and (finished == STEPS or (SAVE_EVERY_STEPS > 0 and finished % SAVE_EVERY_STEPS == 0)):
                ckpt = {
                    "step": finished,
                    "name": name,
                    "batch": int(batch),
                    "encoder": plain_encoder_state(model.encoder),
                }
                save_torch(ROOT / "checkpoints" / f"{name}_step{finished}.pt", ckpt)
                print(json.dumps({"checkpoint": finished, "name": name}), flush=True)
    result = {"name": name, "aborted": aborted, "step50": step50, "completed": int(completed)}
    del model, opt, loader
    gc.collect()
    torch.cuda.empty_cache()
    return result


def attention_builder() -> CausalLoopEarD:
    return CausalLoopEarD(separation=False)


def slot_builder() -> SlotLoopEar:
    return SlotLoopEar(encoder_builder=SlotEncoder)


def background_builder() -> SlotLoopEar:
    def build() -> SlotEncoder:
        return SlotEncoder(slot_layer=BackgroundSlotLayer())

    return SlotLoopEar(encoder_builder=build)


def convglu_builder() -> SlotLoopEar:
    def build() -> SlotEncoder:
        return SlotEncoder(stem=ConvGLUStem(), slot_layer=CausalSlotLayer())

    return SlotLoopEar(encoder_builder=build)


def load_rows() -> list[dict[str, Any]]:
    manifest = load_manifest(MANIFEST)
    rows = items_for(manifest, "h20")
    assert_train_rows(rows)
    digest = sha256_of_ids(rows)
    if digest != H20_ID_SHA or digest != manifest["subset_id_sha256"]["h20"]:
        raise SystemExit(f"h20 id hash {digest}")
    if len(rows) != 7405:
        raise SystemExit(f"h20 clip count {len(rows)}")
    duration = sum(float(row["duration_s"]) for row in rows)
    if abs(duration - H20_SECONDS) > 30.0:
        raise SystemExit(f"h20 duration {duration}")
    return rows


def _forward_pool(encoder: nn.Module, mel: torch.Tensor, frame_valid: torch.Tensor) -> torch.Tensor:
    visible = visible_from_frames(frame_valid)
    if isinstance(encoder, CausalLoopEarDEncoder):
        grid, _summary = encoder(mel, visible)
        return l2_normalize(frequency_pool(grid))
    slots, _summary = encoder(mel, visible)
    return l2_normalize(slots.mean(dim=2))


def eval_one(
    name: str,
    kind: str,
    rows: list[dict[str, Any]],
    mel_bank: nn.Module,
    mean: torch.Tensor,
    std: torch.Tensor,
) -> dict[str, Any]:
    exact = ROOT / "checkpoints" / f"{name}_step{STEPS}.pt"
    if exact.exists():
        path = exact
    else:
        found = sorted((ROOT / "checkpoints").glob(f"{name}_step*.pt"))
        path = found[-1] if found else exact
    if not path.exists():
        return {"name": name, "missing": True}
    state = loadable_encoder_state(torch.load(path, map_location="cpu", weights_only=True)["encoder"])
    built = {
        "attention": attention_builder,
        "slot": slot_builder,
        "background": background_builder,
        "convglu": convglu_builder,
    }[kind]()
    built.encoder.load_state_dict(state)
    encoder = built.encoder.cuda().eval()
    loader = make_loader(rows, 32, 4, SEED + 1009, 0)
    cos_sum = 0.0
    cos_n = 0
    slot_cos = 0.0
    slot_n = 0
    silent_norm = 0.0
    scramble_cos = 0.0
    batches = 0
    for waves, frame_valid in loader:
        waves = waves.cuda()
        frame_valid = frame_valid.cuda()
        mel = mels_from_waves(waves, frame_valid, mel_bank, mean, std)
        with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
            pooled = _forward_pool(encoder, mel, frame_valid).float()
            valid_time = time_valid_from_frames(frame_valid)
            sim = torch.einsum("btd,bsd->bts", pooled, pooled)
            eye = torch.eye(int(pooled.shape[1]), device=pooled.device, dtype=torch.bool)
            mask = valid_time[:, :, None] & valid_time[:, None, :] & ~eye.view(1, eye.shape[0], eye.shape[1])
            if bool(mask.any()):
                cos_sum += float(sim[mask].sum())
                cos_n += int(mask.sum())
            scrambled = make_order_negative(mel, 4, frame_valid)
            if isinstance(scrambled, tuple):
                mel_perm, valid_perm = scrambled
                other = _forward_pool(encoder, mel_perm, valid_perm).float()
                scramble_cos += float((pooled * other).sum(dim=-1).mean())
            zeros = torch.zeros_like(mel)
            silent = _forward_pool(encoder, zeros, frame_valid).float()
            silent_norm += float(silent.norm(dim=-1).mean())
            if kind != "attention":
                visible = visible_from_frames(frame_valid)
                slots, _summary = encoder(mel, visible)
                _hinge, mean_cos = slot_diversity_stats(slots, valid_time)
                slot_cos += float(mean_cos.detach())
                slot_n += 1
        batches += 1
    row = {
        "name": name,
        "kind": kind,
        "checkpoint": path.name,
        "batches": batches,
        "offdiag_cosine": None if cos_n == 0 else cos_sum / float(cos_n),
        "scramble_cosine": None if batches == 0 else scramble_cos / float(batches),
        "silent_norm": None if batches == 0 else silent_norm / float(batches),
        "mean_slot_cosine": None if slot_n == 0 else slot_cos / float(slot_n),
        "scramble_gap": None if batches == 0 else 1.0 - (scramble_cos / float(batches)),
    }
    del built, encoder
    gc.collect()
    torch.cuda.empty_cache()
    return row


def eval_saved(rows: list[dict[str, Any]], mel_bank: nn.Module, mean: torch.Tensor, std: torch.Tensor) -> None:
    kinds = (
        ("run1_ctrl_256", "attention"),
        ("run2_slot_warm", "slot"),
        ("run3_slot_bg", "background"),
        ("run4_convglu_slot", "convglu"),
    )
    rows_out = []
    for name, kind in kinds:
        row = eval_one(name, kind, rows, mel_bank, mean, std)
        rows_out.append(row)
        print(json.dumps({"eval": row}), flush=True)
    payload = {
        "runs": rows_out,
        "steps": STEPS,
        "unavailable": {
            "starss_frame_ap": "STARSS23 audio is not on this box",
            "onset_lift": "STARSS23 audio is not on this box",
            "fsd50k_tag_ap": "the on-box scorer does not fit a tag head",
            "four_example_ap": "the four-example set is not on this box",
            "esc50": "ESC-50 audio is not on this box",
            "within_crop_rank": "the on-box scorer reports cosine, not rank",
        },
    }
    write_json(ROOT / "results" / "scores.json", payload)
    write_json(ROOT / "results" / "capped_eval.json", payload)


def smoke_one(
    name: str,
    build: Callable[[], nn.Module],
    loss_fn: Callable[..., dict[str, torch.Tensor]],
    use_mix: bool,
    mel_bank: nn.Module,
    mean: torch.Tensor,
    std: torch.Tensor,
) -> float:
    batch = 4
    waves = torch.randn(batch, CROP_SAMPLES, device="cuda")
    frame_valid = torch.ones(batch, N_FRAMES, dtype=torch.bool, device="cuda")
    frame_valid[:, -PAD_FRAMES:] = False
    model = build().cuda()
    opt = torch.optim.AdamW(model.student_parameters(), lr=LR, weight_decay=WEIGHT_DECAY, betas=(0.9, 0.999))
    mel = mels_from_waves(waves, frame_valid, mel_bank, mean, std)
    mix_mel = None
    mix_valid = None
    mix_rows = None
    mix_partners = None
    if use_mix:
        mix_gen = torch.Generator().manual_seed(SEED + 11)
        mix_mel, mix_valid, mix_rows, mix_partners = mixture_batch(waves, frame_valid, mix_gen, mel_bank, mean, std, True)
        print(json.dumps({"smoke_mix_rows": 0 if mix_rows is None else int(mix_rows.numel())}), flush=True)
    model.train()
    with torch.amp.autocast("cuda", dtype=torch.bfloat16):
        if use_mix:
            out = loss_fn(
                model,
                mel,
                frame_valid,
                step=0,
                mix_mel=mix_mel,
                mix_frame_valid=mix_valid,
                mix_rows=mix_rows,
                mix_partners=mix_partners,
            )
        else:
            out = loss_fn(model, mel, frame_valid)
    finite = bool(torch.isfinite(out["loss"]).all())
    loss = float(out["loss"].detach().float().cpu())
    if finite:
        opt.zero_grad(set_to_none=True)
        out["loss"].backward()
        torch.nn.utils.clip_grad_norm_(model.student_parameters(), GRAD_CLIP)
        opt.step()
    save_torch(
        ROOT / "checkpoints" / f"{name}_step1.pt",
        {
            "step": 1,
            "name": name,
            "batch": batch,
            "finite": finite,
            "loss": loss,
            "encoder": {key: value.detach().cpu() for key, value in model.encoder.state_dict().items()},
        },
    )
    line = f"{name} step 1 loss {loss} finite {finite} batch {batch}"
    print(line, flush=True)
    print(json.dumps({"checkpoint": 1, "name": name, "finite": finite}), flush=True)
    log_path = ROOT / "results" / "smoke.log"
    log_path.parent.mkdir(parents=True, exist_ok=True)
    with log_path.open("a", encoding="utf-8") as handle:
        handle.write(line + "\n")
    note_progress(name, 1, loss, finite)
    del model, opt
    gc.collect()
    torch.cuda.empty_cache()
    if not finite:
        raise SystemExit(f"{name} step 1 is non-finite")
    return loss


def smoke_main() -> None:
    os.environ.setdefault("HF_HUB_CACHE", str(ROOT / "hf-cache"))
    torch.set_num_threads(1)
    torch.backends.cudnn.benchmark = True
    grid = apply_four_second_grid()
    if spec_mod.N_FRAMES != 400 or spec_mod.GRID_T != 100 or spec_mod.CROP_SAMPLES != 64000:
        raise SystemExit(f"4.0 s grid did not apply: {grid}")
    set_seed(SEED)
    frontend = load_frontend_config(FRONTEND)
    mean = torch.tensor(frontend["mean"], dtype=torch.float32, device="cuda")
    std = torch.tensor(frontend["std"], dtype=torch.float32, device="cuda")
    mel_bank = build_mel().cuda().eval()
    smoke_one("smoke_attention", attention_builder, causal_step_loss, False, mel_bank, mean, std)
    smoke_one("smoke_slot", slot_builder, slot_step_loss, True, mel_bank, mean, std)
    write_json(ROOT / "results" / "smoke_done.json", {"ok": True, "utc": datetime.now(timezone.utc).isoformat()})


def main() -> None:
    if os.environ.get("LOOPEAR_SMOKE") == "1":
        smoke_main()
        return
    os.environ.setdefault("HF_HUB_CACHE", str(ROOT / "hf-cache"))
    torch.set_num_threads(1)
    torch.backends.cudnn.benchmark = True
    grid = apply_four_second_grid()
    if spec_mod.N_FRAMES != 400 or spec_mod.GRID_T != 100 or spec_mod.CROP_SAMPLES != 64000:
        raise SystemExit(f"4.0 s grid did not apply: {grid} spec {spec_mod.N_FRAMES}")
    spec_mod.LR = float(os.environ.get("LOOPEAR_LR", str(LR)))
    workers = resolve_workers()
    if workers > 0:
        torch.multiprocessing.set_sharing_strategy("file_system")
    print(
        json.dumps(
            {
                "compile_slots": os.environ.get("LOOPEAR_COMPILE") == "1",
                "cpu_allowance": cpu_allowance(),
                "dataloader": "waveform",
                "grid": grid,
                "lr": float(spec_mod.LR),
                "mel": "cuda_once_per_batch",
                "memory_allowance": memory_allowance(),
                "load_threads": int(os.environ.get("LOOPEAR_LOAD_THREADS", "0") or "0"),
                "save_every": SAVE_EVERY_STEPS,
                "steps": STEPS,
                "workers": workers,
            }
        ),
        flush=True,
    )
    rows = load_rows()
    missing = [int(row["freesound_id"]) for row in rows if not audio_path(AUDIO_ROOT, row).exists()]
    if missing:
        extract_h20(rows)
    frontend = load_frontend_config(FRONTEND)
    mean = torch.tensor(frontend["mean"], dtype=torch.float32, device="cuda")
    std = torch.tensor(frontend["std"], dtype=torch.float32, device="cuda")
    mel_bank = build_mel().cuda().eval()
    if os.environ.get("LOOPEAR_EVAL_ONLY") == "1":
        eval_saved(rows, mel_bank, mean, std)
        write_json(
            ROOT / "results" / "train_done.json",
            {"eval_only": True, "finished_at": datetime.now(timezone.utc).isoformat(), "steps": STEPS},
        )
        return
    if "LOOPEAR_BATCH" in os.environ:
        batch = int(os.environ["LOOPEAR_BATCH"])
    else:
        batch = choose_batch(mel_bank, mean, std)
    print(json.dumps({"chosen_batch": batch, "steps": STEPS, "workers": workers}), flush=True)
    write_json(
        ROOT / "results" / "plan.json",
        {
            "batch": batch,
            "compile_slots": os.environ.get("LOOPEAR_COMPILE") == "1",
            "dataloader": "waveform",
            "load_threads": int(os.environ.get("LOOPEAR_LOAD_THREADS", "0") or "0"),
            "lr": float(spec_mod.LR),
            "mel": "cuda_once_per_batch",
            "resume_name": os.environ.get("LOOPEAR_RESUME_NAME", ""),
            "resume_step": int(os.environ.get("LOOPEAR_RESUME_STEP", "0") or "0"),
            "save_every": SAVE_EVERY_STEPS,
            "steps": STEPS,
            "workers": workers,
        },
    )
    warm_path = ROOT / "checkpoints" / f"run1_ctrl_256_step{STEPS}.pt"

    def already(name: str) -> bool:
        path = ROOT / "checkpoints" / f"{name}_step{STEPS}.pt"
        if path.exists():
            print(json.dumps({"skip": name, "checkpoint": path.name}), flush=True)
            return True
        return False

    if not already("run1_ctrl_256"):
        if train_run(
            "run1_ctrl_256",
            rows,
            batch,
            workers,
            mel_bank,
            mean,
            std,
            attention_builder,
            causal_step_loss,
            False,
            None,
        )["aborted"]:
            return
    if not warm_path.exists():
        raise SystemExit("run1 did not write the shared step checkpoint")
    warm_state = torch.load(warm_path, map_location="cpu", weights_only=True)["encoder"]
    if not already("run2_slot_warm"):
        if train_run(
            "run2_slot_warm",
            rows,
            batch,
            workers,
            mel_bank,
            mean,
            std,
            slot_builder,
            slot_step_loss,
            True,
            warm_state,
        )["aborted"]:
            return
    if not already("run3_slot_bg"):
        if train_run(
            "run3_slot_bg",
            rows,
            batch,
            workers,
            mel_bank,
            mean,
            std,
            background_builder,
            slot_step_loss,
            True,
            warm_state,
        )["aborted"]:
            return
    if not already("run4_convglu_slot"):
        if train_run(
            "run4_convglu_slot",
            rows,
            batch,
            workers,
            mel_bank,
            mean,
            std,
            convglu_builder,
            slot_step_loss,
            True,
            None,
        )["aborted"]:
            return
    if os.environ.get("LOOPEAR_SKIP_BOX_EVAL") == "1":
        write_json(
            ROOT / "results" / "train_done.json",
            {
                "batch": batch,
                "box_eval": False,
                "compile_slots": os.environ.get("LOOPEAR_COMPILE") == "1",
                "finished_at": datetime.now(timezone.utc).isoformat(),
                "lr": float(spec_mod.LR),
                "steps": STEPS,
                "workers": workers,
            },
        )
        return
    eval_saved(rows, mel_bank, mean, std)
    write_json(
        ROOT / "results" / "train_done.json",
        {
            "batch": batch,
            "compile_slots": os.environ.get("LOOPEAR_COMPILE") == "1",
            "finished_at": datetime.now(timezone.utc).isoformat(),
            "lr": float(spec_mod.LR),
            "steps": STEPS,
            "workers": workers,
        },
    )


if __name__ == "__main__":
    main()
