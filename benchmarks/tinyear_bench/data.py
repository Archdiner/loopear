"""Local audio only. A missing folder is skipped, and sealed splits are refused."""

from __future__ import annotations

import zlib
from pathlib import Path

import numpy as np
import soundfile as sf
from scipy.signal import butter, lfilter

from loopear.d.fsd import audio_path, load_manifest
from loopear.d.spec import SR

REPO = Path(__file__).resolve().parents[2]
FSD_ROOT = REPO / "data" / "raw" / "fsd50k"
MANIFEST = REPO / "data" / "manifests" / "fsd50k_loopear_d.json"
STARSS_MANIFEST = REPO / "data" / "manifests" / "starss23.json"
STARSS_SNAP = Path(
    "/home/ubuntu/.cache/huggingface/hub/datasets--labhamlet--STARSS23/snapshots/"
    "0efc9e66b2b338b70b768352bb47a3f8328aa562"
)
EGO_REAL = REPO / "data" / "external" / "ego_real"
NCSTATE = REPO / "data" / "external" / "ncstate_cough"

SPEECH = {
    "Speech",
    "Female_speech_and_woman_speaking",
    "Male_speech_and_man_speaking",
    "Child_speech_and_kid_speaking",
}
CLAP = {"Clapping"}
KNOCK = {"Knock"}
ALARM = {"Alarm"}
EVENTS = {"speech": SPEECH, "clap": CLAP, "knock": KNOCK, "alarm": ALARM}
BEDS = {
    "Mechanisms",
    "Engine",
    "Engine_starting",
    "Motor_vehicle_(road)",
    "Aircraft",
    "Fixed-wing_aircraft_and_airplane",
    "Traffic_noise_and_roadway_noise",
}
COUGH = {"Cough"}
BREATH = {"Breathing", "Respiratory_sounds", "Gasp"}
EVENT_LABELS = set().union(*EVENTS.values(), COUGH, BREATH)


def refuse_sealed(path: Path) -> None:
    parts = {part.lower() for part in path.parts}
    if "test" in parts:
        raise PermissionError(f"sealed path {path}")


def split_ids(ids: list[str], seed: int) -> tuple[set[str], set[str]]:
    ordered = sorted(set(ids))
    rng = np.random.default_rng(seed)
    rng.shuffle(ordered)
    if len(ordered) < 2:
        return set(), set(ordered)
    cut = len(ordered) // 2
    return set(ordered[:cut]), set(ordered[cut:])


def _local_rows() -> list[dict]:
    manifest = load_manifest(MANIFEST)
    rows = []
    for row in manifest["items"]:
        if row["split"] not in ("train", "val"):
            continue
        path = audio_path(FSD_ROOT, row)
        if path.is_file():
            rows.append(row)
    return rows


def _read(path: Path, frames: int | None = None) -> np.ndarray:
    refuse_sealed(path)
    kwargs = {"dtype": "float32", "always_2d": True}
    if frames is not None:
        kwargs["frames"] = frames
    audio, sample_rate = sf.read(path, **kwargs)
    if int(sample_rate) != SR:
        raise RuntimeError(f"{path} is {sample_rate} Hz")
    return np.ascontiguousarray(audio.mean(axis=1), dtype=np.float32)


def slice_audio(audio: np.ndarray, n_samples: int, key: str) -> np.ndarray | None:
    if int(audio.shape[0]) < n_samples:
        return None
    if int(audio.shape[0]) == n_samples:
        return audio
    start_max = int(audio.shape[0]) - n_samples
    start = zlib.crc32(key.encode("utf-8")) % (start_max + 1)
    return np.ascontiguousarray(audio[start : start + n_samples], dtype=np.float32)


def mix_event(bed: np.ndarray, event: np.ndarray, onset: int, snr_db: float) -> np.ndarray:
    power_e = float(np.mean(event ** 2))
    power_b = float(np.mean(bed ** 2))
    scale = np.sqrt((10.0 ** (snr_db / 10.0)) * max(power_b, 1e-8) / max(power_e, 1e-8))
    mixed = bed.copy()
    mixed[onset : onset + int(event.shape[0])] += event * np.float32(scale)
    return mixed


def causal_lowpass(audio: np.ndarray, cutoff_hz: float, sample_rate: int = SR) -> np.ndarray:
    nyquist = 0.5 * sample_rate
    wn = min(float(cutoff_hz) / nyquist, 0.99)
    b, a = butter(4, wn, btype="low")
    return np.ascontiguousarray(lfilter(b, a, audio).astype(np.float32))


def causal_resample(audio: np.ndarray, src_sr: int, dst_sr: int = SR) -> np.ndarray:
    """Integer-rate conversion with a causal Butterworth. It delays; it does not look ahead."""
    if int(src_sr) == int(dst_sr):
        return np.ascontiguousarray(audio, dtype=np.float32)
    factor = np.gcd(int(src_sr), int(dst_sr))
    up = int(dst_sr) // factor
    down = int(src_sr) // factor
    upsampled = np.zeros(int(audio.shape[0]) * up, dtype=np.float32)
    upsampled[::up] = audio
    cutoff = 0.5 * min(int(src_sr), int(dst_sr))
    nyquist = 0.5 * int(src_sr) * up
    b, a = butter(4, min(cutoff / nyquist, 0.99), btype="low")
    filtered = lfilter(b, a, upsampled) * float(up)
    return np.ascontiguousarray(filtered[::down].astype(np.float32))


def _class_of(labels: set[str], table: dict[str, set[str]]) -> str | None:
    for name, wanted in table.items():
        if labels.intersection(wanted):
            return name
    return None


def load_fsd(seed: int) -> dict:
    rows = _local_rows()
    events: dict[str, list[dict]] = {name: [] for name in EVENTS}
    cough, breath, speech, beds = [], [], [], []
    for row in rows:
        labels = set(row["labels"])
        kind = _class_of(labels, EVENTS)
        if kind is not None:
            events[kind].append(row)
        if labels.intersection(COUGH):
            cough.append(row)
        elif labels.intersection(BREATH):
            breath.append(row)
        if labels.intersection(SPEECH):
            speech.append(row)
        if labels.intersection(BEDS) and not labels.intersection(EVENT_LABELS):
            beds.append(row)
    return {
        "events": events,
        "cough": cough,
        "breath": breath,
        "speech": speech,
        "beds": beds,
        "n_local": len(rows),
        "seed": seed,
    }


def read_fsd_slice(row: dict, n_samples: int) -> np.ndarray | None:
    path = audio_path(FSD_ROOT, row)
    return slice_audio(_read(path), n_samples, f"{row['freesound_id']}:{n_samples}")


def calibration_wave(bed_rows: list[dict], seconds: float) -> tuple[np.ndarray, dict]:
    target = int(seconds * SR)
    parts: list[np.ndarray] = []
    used: list[int] = []
    for row in bed_rows:
        audio = _read(audio_path(FSD_ROOT, row))
        if audio.size == 0:
            continue
        parts.append(audio)
        used.append(int(row["freesound_id"]))
        if sum(int(part.size) for part in parts) >= target:
            break
    if not parts:
        raise RuntimeError("no local mechanical bed audio")
    wave = np.concatenate(parts)
    tiled = False
    if int(wave.size) < target:
        repeats = int(np.ceil(target / float(wave.size)))
        wave = np.tile(wave, repeats)
        tiled = True
    return wave[:target], {"ids": used, "tiled": tiled, "seconds": seconds}


def safe_starss() -> list[dict]:
    if not STARSS_SNAP.is_dir():
        return []
    import json

    manifest = json.loads(STARSS_MANIFEST.read_text(encoding="utf-8"))
    items = []
    for row in manifest["items"]:
        if row["split"] not in ("train", "val"):
            raise PermissionError(f"STARSS row {row['id']} is {row['split']}")
        folder = "train" if row["split"] == "train" else "valid"
        csv_path = STARSS_SNAP / "labels" / folder / f"{row['id']}.csv"
        wav_path = STARSS_SNAP / "original_audios" / f"{row['id']}.wav"
        if not csv_path.is_file() or not wav_path.is_file():
            continue
        refuse_sealed(csv_path)
        refuse_sealed(wav_path)
        items.append({"id": row["id"], "split": row["split"], "csv": csv_path, "wav": wav_path})
    return items


def read_starss(item: dict, max_seconds: float | None = None) -> tuple[np.ndarray, dict[int, list[tuple[int, int]]]]:
    refuse_sealed(item["wav"])
    refuse_sealed(item["csv"])
    info = sf.info(str(item["wav"]))
    frames = None if max_seconds is None else max(int(max_seconds * int(info.samplerate)), 1)
    kwargs = {"dtype": "float32", "always_2d": True}
    if frames is not None:
        kwargs["frames"] = frames
    audio, sample_rate = sf.read(item["wav"], **kwargs)
    if int(audio.shape[1]) < 1:
        raise RuntimeError(f"{item['wav']} has no channels")
    mono = causal_resample(audio[:, 0], int(sample_rate), SR)
    active: dict[int, list[tuple[int, int]]] = {}
    for line in item["csv"].read_text(encoding="utf-8").splitlines():
        cols = [part.strip() for part in line.split(",")]
        if len(cols) < 3 or not cols[0].isdigit():
            continue
        frame = int(cols[0])
        active.setdefault(frame, []).append((int(cols[1]), int(cols[2])))
    # info.frames is unused beyond the read; keep the duration check honest
    if int(info.frames) <= 0:
        raise RuntimeError(f"{item['wav']} is empty")
    return mono, active


def scan_external(root: Path, kinds: tuple[str, ...]) -> dict:
    if not root.is_dir():
        return {"status": "skipped", "reason": f"{root.relative_to(REPO)} is absent", "clips": []}
    clips = []
    for path in sorted(root.rglob("*")):
        if path.suffix.lower() not in {".wav", ".flac"}:
            continue
        refuse_sealed(path)
        name = f"{path.parent.name}/{path.name}".lower()
        kind = next((token for token in kinds if token in name), "unknown")
        session = path.parent.name
        clips.append({"path": str(path), "session": session, "kind": kind})
    if not clips:
        return {"status": "skipped", "reason": f"{root.relative_to(REPO)} has no audio", "clips": []}
    sessions = sorted({clip["session"] for clip in clips})
    return {
        "status": "ready",
        "reason": "",
        "clips": clips,
        "n": len(clips),
        "sessions": sessions,
        "kinds": sorted({clip["kind"] for clip in clips}),
    }


def phase2_manifest() -> dict:
    ego = scan_external(EGO_REAL, ("dregon", "drone", "fan"))
    cough = scan_external(NCSTATE, ("inward", "outward"))
    return {"ego_real": ego, "ncstate_cough": cough}
