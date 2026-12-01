import json
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

import torch

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from loopear.d.diagnostics import peak_rss_gb
from loopear.d.frontend import build_mel, load_frontend_config, normalize_logmel, waveform_logmel
from loopear.d.spec import GRID_F, HOP_SAMPLES, N_FFT, PATCH_FRAMES, SR
from scripts.eval_akash_20000 import (
    REPORT_DIR,
    add_local_probes,
    evaluate_one,
    write_table,
)
from scripts.eval_akash_5000 import load_encoder


STORE = Path("/cursor/stores/bc-01a213ed-7a8a-7981-b509-7012340964c4")
SHOWDOWN = STORE / "internal" / "akash-20000-showdown"
OLD_REPORTS = REPORT_DIR
STREAM_SAMPLES = N_FFT + 999 * HOP_SAMPLES
NEW_RUNS = (
    ("run4_hybrid_slots", "hybrid"),
    ("run5_attn_slots", "slot"),
)


def _ten_second_grid() -> None:
    import loopear.d.causal as causal
    import loopear.d.convglu as convglu
    import loopear.d.model as model
    import loopear.d.slot as slot
    import loopear.d.spec as spec

    for module in (spec, model, causal, slot, convglu):
        module.N_FRAMES = 1000
        module.GRID_T = 250
        module.CROP_SAMPLES = STREAM_SAMPLES


def _latency(kind: str, checkpoint: Path) -> dict[str, float]:
    if torch.cuda.is_available():
        raise SystemExit("cuda is visible; refusing the latency measurement")
    torch.set_num_threads(4)
    _ten_second_grid()
    generator = torch.Generator().manual_seed(42)
    wave = torch.randn(STREAM_SAMPLES, generator=generator)
    spec = waveform_logmel(wave, build_mel())
    if int(spec.shape[0]) != 1000:
        raise RuntimeError(f"10-second stream produced {spec.shape[0]} frames")
    config = load_frontend_config(ROOT / "data/manifests/loopear_d_frontend.json")
    mean = torch.tensor(config["mean"], dtype=torch.float32)
    std = torch.tensor(config["std"], dtype=torch.float32)
    mel = normalize_logmel(spec, mean, std).unsqueeze(0)
    visible = torch.ones(1, 250, GRID_F, dtype=torch.bool)
    encoder = load_encoder(checkpoint, kind)
    encoder.eval()
    with torch.inference_mode():
        encoder(mel, visible)
        started = time.perf_counter()
        encoder(mel, visible)
        wall_s = time.perf_counter() - started
    return {"wall_ms": float(wall_s * 1000.0), "peak_rss_mb": float(peak_rss_gb() * 1024.0)}


def _saved_row(name: str) -> dict[str, Any]:
    path = OLD_REPORTS / f"{name}.json"
    row = json.loads(path.read_text(encoding="utf-8"))
    if row.get("name") != name or row.get("silent_clip_loss") is None or row.get("geometry_done") is not True:
        raise SystemExit(f"{name} has no finished local report")
    return row


def main() -> None:
    if len(sys.argv) == 4 and sys.argv[1] == "--latency":
        print(json.dumps(_latency(sys.argv[2], Path(sys.argv[3])), sort_keys=True), flush=True)
        return
    if torch.cuda.is_available():
        raise SystemExit("cuda is visible; refusing the local eval")
    torch.set_num_threads(4)
    rows = [_saved_row("run1_attn"), _saved_row("run3_convglu")]
    from scripts.eval_akash_5000 import _causal_eval, _protocol
    from loopear.d.fsd import items_for, load_manifest
    from loopear.d.spec import GRID_T, N_FRAMES

    if int(GRID_T) != 50 or int(N_FRAMES) != 200:
        raise SystemExit(f"protocol grid drifted before scoring: GRID_T {GRID_T} N_FRAMES {N_FRAMES}")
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
    report_dir = SHOWDOWN / "reports"
    scored = []
    for name, kind in NEW_RUNS:
        checkpoint = SHOWDOWN / "checkpoints" / f"{name}_step20000.pt"
        scored.append(evaluate_one(name, kind, mel_bank, mean, std, proto, causal, checkpoint, report_dir))
    for row in scored:
        row = add_local_probes(row, train_rows, mel_bank, mean, std)
        checkpoint = Path(row["checkpoint_path"])
        proc = subprocess.run(
            [sys.executable, str(Path(__file__).resolve()), "--latency", row["kind"], str(checkpoint)],
            cwd=str(ROOT),
            capture_output=True,
            text=True,
            check=False,
        )
        if proc.returncode != 0:
            raise SystemExit(proc.stderr[-2000:] or proc.stdout[-2000:])
        latency = json.loads(proc.stdout.strip().splitlines()[-1])
        row["stream10s_ms"] = latency["wall_ms"]
        (report_dir / f"{row['name']}.json").write_text(json.dumps(row, indent=2, sort_keys=True) + "\n", encoding="utf-8")
        rows.append(row)
    lease_path = SHOWDOWN / "lease.json"
    lease = json.loads(lease_path.read_text(encoding="utf-8")) if lease_path.exists() else {}
    write_table(rows, lease)
    print(json.dumps({"table": str(STORE / "docs" / "akash-20000-table.md")}), flush=True)


if __name__ == "__main__":
    main()
