import json
import sys
from pathlib import Path
from typing import Any

import torch

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from loopear.d.four_second import CROP_SAMPLES, PAD_FRAMES, apply_four_second_grid
from loopear.d.frontend import build_mel, load_frontend_config
from loopear.d.fsd import items_for, load_manifest
from loopear.d import spec as spec_mod
from loopear.d.spec import GRID_T, N_FRAMES
from scripts.eval_akash_5000 import geometry, load_encoder, starss_readouts
from scripts.overnight_4090 import mels_from_waves
from scripts.train_akash_20000 import checkpoint_is_full, silent_nce


STORE = Path("/cursor/stores/bc-01a213ed-7a8a-7981-b509-7012340964c4")
CKPT_DIR = STORE / "internal" / "akash-20000" / "checkpoints"
RESULT_DIR = STORE / "internal" / "akash-20000" / "results"
REPORT_DIR = STORE / "internal" / "akash-20000" / "reports"
TABLE_PATH = STORE / "docs" / "akash-20000-table.md"
SEED = 42
RUNS = (
    ("run1_attn", "attention"),
    ("run3_convglu", "convglu"),
)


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


def _cell(value: Any) -> str:
    if value is None:
        return "—"
    if isinstance(value, float):
        return f"{value:.4f}"
    return str(value)


def load_full(path: Path, kind: str) -> torch.nn.Module:
    blob = torch.load(path, map_location="cpu", weights_only=False)
    if not checkpoint_is_full(blob):
        raise SystemExit(f"{path.name} is not a full-state checkpoint")
    from scripts.eval_akash_5000 import _builders

    model = _builders()[kind]()
    encoder = load_encoder(path, kind)
    model.encoder = encoder
    model.teacher_encoder.load_state_dict(blob["teacher"])
    model.predictor.load_state_dict(blob["predictor"])
    model.order_head.load_state_dict(blob["order_head"])
    model.eval()
    for param in model.parameters():
        param.requires_grad_(False)
    return model


def measure_silent(model: torch.nn.Module, kind: str, mel_bank, mean: torch.Tensor, std: torch.Tensor) -> float:
    apply_four_second_grid()
    waves = torch.zeros(4, CROP_SAMPLES)
    valid = torch.ones(4, int(spec_mod.N_FRAMES), dtype=torch.bool)
    valid[:, -PAD_FRAMES:] = False
    mel = mels_from_waves(waves, valid, mel_bank, mean, std)
    model.eval()
    with torch.no_grad():
        value = silent_nce(model, mel, valid, kind)
    number = float(value.detach().float().cpu())
    if number != number:
        raise RuntimeError(f"{kind} silent-clip NCE is non-finite")
    return number


def evaluate_one(
    name: str,
    kind: str,
    mel_bank,
    mean,
    std,
    proto,
    causal,
    checkpoint: Path | None = None,
    report_dir: Path | None = None,
) -> dict[str, Any]:
    path = checkpoint or (CKPT_DIR / f"{name}_step20000.pt")
    report_root = report_dir or REPORT_DIR
    if not path.exists():
        raise FileNotFoundError(path)
    cached = report_root / f"{name}.json"
    if cached.exists():
        row = json.loads(cached.read_text(encoding="utf-8"))
        if row.get("silent_clip_loss") is not None and row.get("geometry_done"):
            return row
    else:
        row = None
    report_root.mkdir(parents=True, exist_ok=True)
    encoder = load_encoder(path, kind)
    report = report_root / f"{name}-protocol.json"
    local_report = Path("/tmp/loopear-rerun/reports-20000") / f"{name}-protocol.json"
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
        "checkpoint": path.name,
        "esc50": esc.get("accuracy"),
        "esc50_n": esc.get("n_clips"),
        "four_example_ap": payload.get("four_example_ap"),
        "kind": kind,
        "name": name,
        "n_onsets": payload.get("n_onsets"),
        "onset_lift": payload.get("onset_lift"),
        "overlap_1": mean_read.get("overlap_1"),
        "overlap_2": mean_read.get("overlap_2"),
        "overlap_3plus": mean_read.get("overlap_3plus"),
        "protocol_windows": payload.get("n_windows"),
        "readout_concat": readouts["concat"].get("starss_frame_ap"),
        "readout_max": readouts["max"].get("starss_frame_ap"),
        "readout_mean": mean_read.get("starss_frame_ap"),
        "starss_frame_ap": payload.get("starss_frame_ap"),
        "step20000_loss": _loss_at(name, 20000),
        "step50_loss": _loss_at(name, 50),
        "tag_ap": payload.get("tag_ap"),
        "checkpoint_path": str(path),
    }
    del encoder
    cached.write_text(json.dumps(row, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps({"scored": name, "starss_frame_ap": row["starss_frame_ap"], "tag_ap": row["tag_ap"]}), flush=True)
    return row


def add_local_probes(row: dict[str, Any], train_rows, mel_bank, mean, std) -> dict[str, Any]:
    if row.get("silent_clip_loss") is not None and row.get("geometry_done"):
        return row
    path = Path(row["checkpoint_path"]) if row.get("checkpoint_path") else CKPT_DIR / f"{row['name']}_step20000.pt"
    if row.get("scramble_gap") is None:
        encoder = load_encoder(path, row["kind"])
        row.update(geometry(encoder, row["kind"], train_rows, mel_bank, mean, std))
        row["geometry_done"] = True
        del encoder
    model = load_full(path, row["kind"])
    row["silent_clip_loss"] = measure_silent(model, row["kind"], mel_bank, mean, std)
    del model
    if row.get("checkpoint_path"):
        report_path = Path(row["checkpoint_path"]).resolve().parent.parent / "reports" / f"{row['name']}.json"
    else:
        report_path = REPORT_DIR / f"{row['name']}.json"
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(json.dumps(row, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps({"silent_nce": row["silent_clip_loss"], "name": row["name"]}), flush=True)
    return row


def write_table(rows: list[dict[str, Any]], lease: dict[str, Any]) -> None:
    headers = (
        "run",
        "step 50 loss",
        "step 20000 loss",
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
        "step20000_loss",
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
        "stream10s_ms",
    )
    lines = [
        "# 20,000-step 4090 comparison",
        "",
        "Run 2, the symmetric slot run, was dropped after repeated non-finite loss. "
        "It has no step-20000 checkpoint. "
        "Run 1 is the attention control and run 3 is the Conv-GLU slot run, both left as already scored. "
        "Run 4 is a causal Conv-GLU stem with two non-adjacent causal attention layers, K=4 symmetric slots, and a learned gate around the slot layer. "
        "Run 5 is a causal attention stem plus K=4 symmetric slots, with no background-slot bias. "
        "The background slot is not in this comparison. "
        "The 10 s latency column is one CPU forward of a 10-second mel after one warmup, on four threads. "
        "Perception probes use the committed 2.0 s protocol. "
        "Scramble gap, within-crop rank, slot cosine, and silent-clip NCE use the 4.0 s training grid. "
        "Silent-clip NCE is the predictive loss of a zero waveform under the saved EMA teacher and predictive heads. "
        "ESC-50 is the polyphonic stress accuracy, a background-plus-transient choice with chance 0.5. "
        "Overlap is the number of active STARSS classes in a frame, scored with the mean readout.",
        "",
        "| " + " | ".join(headers) + " |",
        "| " + " | ".join("---" for _ in headers) + " |",
    ]
    for row in rows:
        lines.append("| " + " | ".join(_cell(row.get(key)) for key in keys) + " |")
    lines.extend(
        [
            "",
            "Run 1 and run 3 used lease `1796035694765`, which read back `closed` at $0.3533/hr.",
            f"The showdown lease `{lease.get('dseq')}` read back `{lease.get('readback_state')}` at ${lease.get('hourly_usd')}/hr.",
            "",
        ]
    )
    TABLE_PATH.parent.mkdir(parents=True, exist_ok=True)
    TABLE_PATH.write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    if int(GRID_T) != 50 or int(N_FRAMES) != 200:
        raise SystemExit(f"protocol grid drifted before scoring: GRID_T {GRID_T} N_FRAMES {N_FRAMES}")
    if torch.cuda.is_available():
        raise SystemExit("cuda is visible; refusing the local eval")
    missing = [name for name, _kind in RUNS if not (CKPT_DIR / f"{name}_step20000.pt").exists()]
    if missing:
        raise SystemExit(f"missing step-20000 checkpoints: {missing}")
    torch.set_num_threads(4)
    import os

    os.chdir(ROOT)
    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    from scripts.eval_akash_5000 import _causal_eval, _protocol

    proto = _protocol()
    causal = _causal_eval()
    manifest = load_manifest(ROOT / "data" / "manifests" / "fsd50k_loopear_d.json")
    train_rows = items_for(manifest, "h5")
    for row in train_rows:
        if row["split"] == "test":
            raise PermissionError("protocol tried to read the sealed FSD50K test split")
    config = load_frontend_config(ROOT / "data" / "manifests" / "loopear_d_frontend.json")
    mean = torch.tensor(config["mean"], dtype=torch.float32)
    std = torch.tensor(config["std"], dtype=torch.float32)
    mel_bank = build_mel()
    rows = [evaluate_one(name, kind, mel_bank, mean, std, proto, causal) for name, kind in RUNS]
    rows = [add_local_probes(row, train_rows, mel_bank, mean, std) for row in rows]
    lease_path = STORE / "internal" / "akash-20000" / "lease.json"
    lease = json.loads(lease_path.read_text(encoding="utf-8")) if lease_path.exists() else {}
    write_table(rows, lease)
    print(json.dumps({"table": str(TABLE_PATH)}), flush=True)


if __name__ == "__main__":
    main()
