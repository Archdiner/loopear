import importlib.util
import json
import sys
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np
import torch

from loopear.data import STARSS23_CLASSES, rasterize_starss_frames_50hz
from loopear.d.causal import frequency_pool, l2_normalize, make_order_negative, time_valid_from_frames, visible_from_frames
from loopear.d.diagnostics import embedding_diagnostics
from loopear.d.frontend import build_mel, load_frontend_config, waveform_logmel
from loopear.d.fsd import audio_path, items_for, load_manifest
from loopear.d.probe import fixed_project, macro_average_precision
from loopear.d.protocol import event_window_starts, starss_keep
from loopear.d.slot import slot_diversity_stats
from loopear.d.spec import D_MODEL, GRID_T, HOP_SAMPLES, N_FRAMES, SR
from loopear.encoder import load_mono_audio


STORE = Path("/cursor/stores/bc-01a213ed-7a8a-7981-b509-7012340964c4")
CKPT_DIR = STORE / "internal" / "akash-5000" / "checkpoints"
RESULT_DIR = STORE / "internal" / "akash-5000" / "results"
REPORT_DIR = STORE / "internal" / "akash-5000" / "reports"
TABLE_PATH = STORE / "docs" / "akash-5000-table.md"
AUDIO_ROOT = ROOT / "data" / "raw" / "fsd50k"
SEED = 42
RUNS = (
    ("run1_ctrl_256", "attention"),
    ("run2_slot_warm", "slot"),
    ("run3_slot_bg", "background"),
    ("run4_convglu_slot", "convglu"),
)
SILENT_REASON = (
    "The checkpoint stores the student encoder only. "
    "The EMA teacher and the predictive heads were not saved, so the trained loss on a silent clip cannot be recomputed."
)


def _protocol():
    path = ROOT / "scripts" / "eval_loopear_protocol.py"
    spec = importlib.util.spec_from_file_location("eval_loopear_protocol_5000", path)
    if spec is None or spec.loader is None:
        raise ImportError(path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _causal_eval():
    path = ROOT / "scripts" / "eval_loopear_causal.py"
    spec = importlib.util.spec_from_file_location("eval_loopear_causal_5000", path)
    if spec is None or spec.loader is None:
        raise ImportError(path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _builders():
    from loopear.d.hybrid import HybridSlotEncoder
    from loopear.d.slot import SlotLoopEar
    from scripts.overnight_4090 import attention_builder, background_builder, convglu_builder, slot_builder

    def hybrid_builder() -> SlotLoopEar:
        return SlotLoopEar(encoder_builder=HybridSlotEncoder)

    return {
        "attention": attention_builder,
        "slot": slot_builder,
        "background": background_builder,
        "convglu": convglu_builder,
        "hybrid": hybrid_builder,
    }


def load_encoder(path: Path, kind: str) -> torch.nn.Module:
    try:
        blob = torch.load(path, map_location="cpu", weights_only=True)
    except Exception:
        blob = torch.load(path, map_location="cpu", weights_only=False)
    model = _builders()[kind]()
    state = blob["encoder"]
    if any(key.startswith("_orig_mod.") for key in state):
        state = {key.removeprefix("_orig_mod."): value for key, value in state.items()}
    model.encoder.load_state_dict(state)
    model.encoder.eval()
    for param in model.encoder.parameters():
        param.requires_grad_(False)
    return model.encoder


def _pool(bank: torch.Tensor, how: str) -> torch.Tensor:
    if how == "mean":
        return bank.mean(dim=2)
    if how == "max":
        return bank.amax(dim=2)
    flat = bank.flatten(2)
    b, t, _c = flat.shape
    projected = fixed_project(flat.reshape(b * t, flat.shape[-1]), D_MODEL, SEED)
    return projected.view(b, t, D_MODEL)


def _representation(encoder: torch.nn.Module, mel: torch.Tensor, visible: torch.Tensor) -> torch.Tensor:
    with torch.inference_mode():
        first, _second = encoder(mel, visible)
    if first.ndim != 4:
        raise RuntimeError(f"encoder returned {tuple(first.shape)}")
    return first


def _ap(y_true: np.ndarray, scores: np.ndarray) -> float | None:
    if y_true.shape[0] == 0:
        return None
    found = macro_average_precision(y_true, scores)
    value = found.get("macro_ap")
    return None if value is None else float(value)


def _overlap_ap(y_kept: np.ndarray, scores: np.ndarray, counts: np.ndarray, low: int, high: int | None) -> float | None:
    if high is None:
        mask = counts >= low
    else:
        mask = (counts >= low) & (counts <= high)
    if int(mask.sum()) < 2:
        return None
    return _ap(y_kept[mask], scores[mask])


def starss_readouts(encoder: torch.nn.Module, mel_bank, mean: torch.Tensor, std: torch.Tensor, proto) -> dict[str, Any]:
    manifest = load_manifest(ROOT / "data" / "manifests" / "starss23.json")
    clips = []
    for row in manifest["items"]:
        if row["split"] not in ("train", "val"):
            raise PermissionError(f"STARSS manifest row {row['id']} is {row['split']}")
        from huggingface_hub import hf_hub_download

        wav_src = hf_hub_download("labhamlet/STARSS23", "original_audios/" + row["id"] + ".wav", repo_type="dataset")
        events = proto._parse_events(Path(proto._label_csv(row["id"])).read_text(encoding="utf-8"))
        wav = load_mono_audio(wav_src, target_sr=SR, channel=0)
        spec = waveform_logmel(torch.from_numpy(wav), mel_bank)
        duration = float(wav.shape[0]) / float(SR)
        starts = event_window_starts(duration, [(idx * 0.1, cls) for idx, cls in events], max_windows=6)
        windows = []
        for start_s in starts:
            sample = int(round(start_s * SR))
            sample = min(sample, max(int(wav.shape[0]) - 1, 0))
            if sample + int(proto.CROP_SAMPLES) > int(wav.shape[0]):
                sample = max(int(wav.shape[0]) - int(proto.CROP_SAMPLES), 0)
            frame = sample // HOP_SAMPLES
            norm, valid = proto._window(spec, frame, mean, std)
            if not bool(valid.any()):
                continue
            visible = visible_from_frames(valid.unsqueeze(0))
            if not bool(visible.flatten(1).any()):
                continue
            bank = _representation(encoder, norm.unsqueeze(0), visible)
            labels = rasterize_starss_frames_50hz(
                events,
                float(sample) / float(SR),
                int(GRID_T),
                len(STARSS23_CLASSES),
                hop_e=0.04,
                label_hop_s=0.1,
            )
            windows.append(
                {
                    "mean": _pool(bank, "mean")[0].detach().float().cpu(),
                    "max": _pool(bank, "max")[0].detach().float().cpu(),
                    "concat": _pool(bank, "concat")[0].detach().float().cpu(),
                    "y": labels,
                }
            )
        clips.append({"id": row["id"], "split": row["split"], "windows": windows})
        print(f"starss readout {row['id']} windows {len(windows)}", flush=True)

    def _collect(group, key):
        xs, ys, files, y_windows = [], [], [], []
        for file_index, clip in enumerate(group):
            for window in clip["windows"]:
                xs.append(window[key])
                ys.append(window["y"])
                files.append(np.full(window["y"].shape[0], file_index, dtype=np.int64))
                y_windows.append(window["y"])
        if not xs:
            raise RuntimeError("STARSS split produced no windows")
        return torch.cat(xs, dim=0), np.concatenate(ys, axis=0), np.concatenate(files, axis=0), y_windows

    train_clips = [clip for clip in clips if clip["split"] == "train"]
    val_clips = [clip for clip in clips if clip["split"] == "val"]
    out: dict[str, Any] = {}
    onset = None
    for key in ("mean", "max", "concat"):
        x_train, y_train, files_train, _train_windows = _collect(train_clips, key)
        x_val, y_val, files_val, window_labels = _collect(val_clips, key)
        keep, _detail = starss_keep(y_train, y_val, files_train, files_val, min_files=2, min_frames=40)
        if int(keep.sum()) == 0:
            out[key] = {"starss_frame_ap": None, "overlap_1": None, "overlap_2": None, "overlap_3plus": None}
            continue
        y_tr = torch.from_numpy(y_train[:, keep])
        y_va = torch.from_numpy(y_val[:, keep])
        x_tr = fixed_project(x_train, D_MODEL, SEED)
        x_va = fixed_project(x_val, D_MODEL, SEED)
        scores = proto._scores(x_tr, y_tr, x_va, SEED)
        kept = y_va.numpy()
        counts = y_val.sum(axis=1)
        out[key] = {
            "starss_frame_ap": _ap(kept, scores),
            "overlap_1": _overlap_ap(kept, scores, counts, 1, 1),
            "overlap_2": _overlap_ap(kept, scores, counts, 2, 2),
            "overlap_3plus": _overlap_ap(kept, scores, counts, 3, None),
            "n_val_frames": int(y_val.shape[0]),
            "n_overlap_1": int((counts == 1).sum()),
            "n_overlap_2": int((counts == 2).sum()),
            "n_overlap_3plus": int((counts >= 3).sum()),
        }
        if key == "mean":
            label_windows = [window[:, keep] for window in window_labels]
            pieces = []
            cursor = 0
            for window in label_windows:
                n_frames = window.shape[0]
                pieces.append(scores[cursor : cursor + n_frames])
                cursor += n_frames
            onset = proto._onset_within_windows(label_windows, pieces)
    out["onset_lift"] = None if onset is None else onset["mean_lift"]
    out["n_onsets"] = None if onset is None else onset["n_onsets"]
    return out


def _loss_at(name: str, step: int) -> float | None:
    path = RESULT_DIR / f"{name}.jsonl"
    if not path.exists():
        return None
    target = step - 1
    found = None
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        try:
            row = json.loads(line)
        except json.JSONDecodeError:
            continue
        if int(row.get("step", -1)) == target and int(row.get("finite", 0)) == 1:
            found = float(row["loss"])
    return found


def geometry(encoder: torch.nn.Module, kind: str, rows: list[dict[str, Any]], mel_bank, mean: torch.Tensor, std: torch.Tensor) -> dict[str, Any]:
    from loopear.d.four_second import apply_four_second_grid
    from scripts.overnight_4090 import load_crop, mels_from_waves

    apply_four_second_grid()
    generator = torch.Generator().manual_seed(SEED + 1009)
    order = torch.randperm(len(rows), generator=generator).tolist()
    batch = 8
    n_batches = 4
    gap_sum = 0.0
    gap_n = 0
    rank_sum = 0.0
    rank_n = 0
    slot_sum = 0.0
    slot_n = 0
    cursor = 0
    for _ in range(n_batches):
        chosen = order[cursor : cursor + batch]
        cursor += batch
        crops = [load_crop(audio_path(AUDIO_ROOT, rows[index]), generator) for index in chosen]
        waves = torch.stack([wave for wave, _valid in crops])
        frame_valid = torch.stack([valid for _wave, valid in crops])
        mel = mels_from_waves(waves, frame_valid, mel_bank, mean, std)
        visible = visible_from_frames(frame_valid)
        bank = _representation(encoder, mel, visible)
        pooled = l2_normalize(frequency_pool(bank) if kind == "attention" else bank.mean(dim=2))
        scrambled = make_order_negative(mel, 4, frame_valid)
        if not isinstance(scrambled, tuple):
            raise RuntimeError("order negative did not return the validity mask")
        mel_perm, valid_perm = scrambled
        other_bank = _representation(encoder, mel_perm, visible_from_frames(valid_perm))
        other = l2_normalize(frequency_pool(other_bank) if kind == "attention" else other_bank.mean(dim=2))
        valid_time = time_valid_from_frames(frame_valid)
        cos = (pooled * other).sum(dim=-1)
        if bool(valid_time.any()):
            gap_sum += float(cos[valid_time].sum())
            gap_n += int(valid_time.sum())
        if kind == "attention":
            for row_index in range(int(pooled.shape[0])):
                kept = pooled[row_index][valid_time[row_index]]
                if int(kept.shape[0]) >= 2:
                    rank_sum += float(embedding_diagnostics(kept)["effective_rank"])
                    rank_n += 1
        else:
            slots = bank
            _hinge, mean_cos = slot_diversity_stats(slots, valid_time)
            if bool(valid_time.any()):
                n_valid = int(valid_time.sum())
                slot_sum += float(mean_cos) * n_valid
                slot_n += n_valid
            for row_index in range(int(slots.shape[0])):
                kept = slots[row_index][valid_time[row_index]]
                flat = kept.reshape(-1, int(kept.shape[-1]))
                if int(flat.shape[0]) >= 2:
                    rank_sum += float(embedding_diagnostics(flat)["effective_rank"])
                    rank_n += 1
    return {
        "scramble_gap": None if gap_n == 0 else 1.0 - (gap_sum / float(gap_n)),
        "within_crop_rank": None if rank_n == 0 else rank_sum / float(rank_n),
        "mean_slot_cosine": None if kind == "attention" or slot_n == 0 else slot_sum / float(slot_n),
        "geometry_crops": batch * n_batches,
    }


def _cell(value: Any) -> str:
    if value is None:
        return "—"
    if isinstance(value, float):
        return f"{value:.4f}"
    return str(value)


def write_table(rows: list[dict[str, Any]], lease: dict[str, Any]) -> None:
    headers = (
        "run",
        "step 50 loss",
        "step 5000 loss",
        "STARSS AP",
        "overlap 1",
        "overlap 2",
        "overlap 3+",
        "onset",
        "tag AP",
        "four-example AP",
        "ESC-50",
        "silent loss",
        "scramble gap",
        "within-crop rank",
        "slot cosine",
        "readout mean",
        "readout max",
        "readout concat",
    )
    keys = (
        "name",
        "step50_loss",
        "step5000_loss",
        "starss_frame_ap",
        "overlap_1",
        "overlap_2",
        "overlap_3plus",
        "onset_lift",
        "tag_ap",
        "four_example_ap",
        "esc50",
        "silent_clip_loss",
        "scramble_gap",
        "within_crop_rank",
        "mean_slot_cosine",
        "readout_mean",
        "readout_max",
        "readout_concat",
    )
    lines = [
        "# 5,000-step 4090 comparison",
        "",
        "Perception probes use the committed 2.0 s protocol. Scramble gap, within-crop rank, and slot cosine use 32 random 4.0 s training crops. "
        "Overlap is the number of active STARSS classes in a frame, scored with the mean readout. "
        "Readouts are STARSS frame AP after mean, max, or concatenated pooling. "
        "Concatenated pooling is projected to 96 dimensions with the fixed seed-42 matrix before the probe. "
        "ESC-50 is the polyphonic stress accuracy, a background-plus-transient choice with chance 0.5.",
        "",
        "| " + " | ".join(headers) + " |",
        "| " + " | ".join("---" for _ in headers) + " |",
    ]
    for row in rows:
        lines.append("| " + " | ".join(_cell(row.get(key)) for key in keys) + " |")
    lines.extend(
        [
            "",
            f"Silent-clip loss: {SILENT_REASON}",
            "",
            f"Lease `{lease.get('dseq')}` read back `{lease.get('readback_state')}` at ${lease.get('hourly_usd')}/hr.",
            "",
        ]
    )
    TABLE_PATH.parent.mkdir(parents=True, exist_ok=True)
    TABLE_PATH.write_text("\n".join(lines), encoding="utf-8")


def _part(name: str) -> Path:
    return REPORT_DIR / f"{name}.json"


def evaluate_one(name: str, kind: str, train_rows, val_rows, mel_bank, mean, std, proto, causal) -> dict[str, Any]:
    path = CKPT_DIR / f"{name}_step5000.pt"
    if not path.exists():
        raise FileNotFoundError(path)
    cached = _part(name)
    if cached.exists():
        return json.loads(cached.read_text(encoding="utf-8"))
    encoder = load_encoder(path, kind)
    report = REPORT_DIR / f"{name}-protocol.json"
    local_report = Path("/tmp/loopear-rerun/reports") / f"{name}-protocol.json"
    if report.exists():
        payload = json.loads(report.read_text(encoding="utf-8"))
    elif local_report.exists():
        payload = json.loads(local_report.read_text(encoding="utf-8"))
        report.write_text(local_report.read_text(encoding="utf-8"), encoding="utf-8")
    else:
        local_report.parent.mkdir(parents=True, exist_ok=True)
        payload = causal.score_causal_control(path, local_report, encoder=encoder)
        report.write_text(local_report.read_text(encoding="utf-8"), encoding="utf-8")
    readouts = starss_readouts(encoder, mel_bank, mean, std, proto)
    from loopear.d.esc50_stress import load_esc50_train, score_esc50_ood

    examples = load_esc50_train(ROOT / "data" / "esc50_cache")
    esc = score_esc50_ood(encoder, examples, mean, std, mel_bank, seed=SEED)
    mean_read = readouts["mean"]
    row = {
        "name": name,
        "kind": kind,
        "checkpoint": path.name,
        "step50_loss": _loss_at(name, 50),
        "step5000_loss": _loss_at(name, 5000),
        "starss_frame_ap": payload.get("starss_frame_ap"),
        "overlap_1": mean_read.get("overlap_1"),
        "overlap_2": mean_read.get("overlap_2"),
        "overlap_3plus": mean_read.get("overlap_3plus"),
        "onset_lift": payload.get("onset_lift"),
        "tag_ap": payload.get("tag_ap"),
        "four_example_ap": payload.get("four_example_ap"),
        "esc50": esc.get("accuracy"),
        "silent_clip_loss": None,
        "scramble_gap": None,
        "within_crop_rank": None,
        "mean_slot_cosine": None,
        "readout_mean": mean_read.get("starss_frame_ap"),
        "readout_max": readouts["max"].get("starss_frame_ap"),
        "readout_concat": readouts["concat"].get("starss_frame_ap"),
        "n_onsets": payload.get("n_onsets"),
        "esc50_n": esc.get("n_clips"),
        "protocol_windows": payload.get("n_windows"),
    }
    del encoder
    cached.write_text(json.dumps(row, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps({"scored": name, "tag_ap": row["tag_ap"], "starss_frame_ap": row["starss_frame_ap"]}), flush=True)
    return row


def add_geometry(row: dict[str, Any], train_rows, mel_bank, mean, std) -> dict[str, Any]:
    if row.get("scramble_gap") is not None or row.get("geometry_done"):
        return row
    encoder = load_encoder(CKPT_DIR / f"{row['name']}_step5000.pt", row["kind"])
    stats = geometry(encoder, row["kind"], train_rows, mel_bank, mean, std)
    row.update(stats)
    row["geometry_done"] = True
    _part(row["name"]).write_text(json.dumps(row, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    del encoder
    return row


def main() -> None:
    if int(GRID_T) != 50 or int(N_FRAMES) != 200:
        raise SystemExit(f"protocol grid drifted before scoring: GRID_T {GRID_T} N_FRAMES {N_FRAMES}")
    if torch.cuda.is_available():
        raise SystemExit("cuda is visible; refusing the local eval")
    missing = [name for name, _kind in RUNS if not (CKPT_DIR / f"{name}_step5000.pt").exists()]
    if missing:
        raise SystemExit(f"missing step-5000 checkpoints: {missing}")
    torch.set_num_threads(4)
    import os

    os.chdir(ROOT)
    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    proto = _protocol()
    causal = _causal_eval()
    manifest = load_manifest(ROOT / "data" / "manifests" / "fsd50k_loopear_d.json")
    train_rows = items_for(manifest, "h5")
    val_rows = proto._official_val(manifest, 640)
    for row in train_rows + val_rows:
        if row["split"] == "test":
            raise PermissionError("protocol tried to read the sealed FSD50K test split")
    causal._ensure_audio(train_rows + val_rows)
    config = load_frontend_config(ROOT / "data" / "manifests" / "loopear_d_frontend.json")
    mean = torch.tensor(config["mean"], dtype=torch.float32)
    std = torch.tensor(config["std"], dtype=torch.float32)
    mel_bank = build_mel()
    rows = [evaluate_one(name, kind, train_rows, val_rows, mel_bank, mean, std, proto, causal) for name, kind in RUNS]
    rows = [add_geometry(row, train_rows, mel_bank, mean, std) for row in rows]
    lease_path = STORE / "internal" / "akash-5000" / "lease.json"
    lease = json.loads(lease_path.read_text(encoding="utf-8")) if lease_path.exists() else {}
    write_table(rows, lease)
    print(json.dumps({"table": str(TABLE_PATH)}), flush=True)


if __name__ == "__main__":
    main()
