"""Run TinyEar bench v2. `--smoke` stays under a minute. `--full` writes the report."""

from __future__ import annotations

import argparse
import json
import time
import warnings

import numpy as np
import torch

from benchmarks.tinyear_bench.data import load_fsd
from benchmarks.tinyear_bench.grid import SILENT_NCE_MIN, jsonable
from benchmarks.tinyear_bench.report import write_full
from benchmarks.tinyear_bench.tracks import (
    BenchConfig,
    build_models,
    gate_track1,
    gate_track3,
    phase2,
    profile_models,
    track_cough,
    track_starss,
    track_wake,
)


def _silent_gates(notes: dict) -> list[dict]:
    gates = []
    for name in ("run5_attn_slots", "run1_attn"):
        note = notes.get(name) or {"status": "absent", "reason": "checkpoint was not considered"}
        value = note.get("silent_nce")
        passed = note.get("status") == "scored" and value is not None and float(value) > SILENT_NCE_MIN
        if value is not None:
            reason = f"silent NCE {float(value):.4f}"
        else:
            reason = note.get("reason") or note.get("status") or "silent NCE is not above 4.290"
        gates.append({"name": f"silent NCE {name} > 4.290", "result": "PASS" if passed else "FAIL", "reason": reason})
    return gates


def run(smoke: bool) -> dict:
    warnings.filterwarnings("ignore", category=UserWarning)
    cfg = BenchConfig.build(smoke)
    torch.set_num_threads(4)
    np.random.seed(cfg.seed)
    started = time.perf_counter()
    print("load", flush=True)
    models, notes = build_models()
    print("models", list(models), flush=True)
    fsd = load_fsd(cfg.seed)
    print("track1", flush=True)
    wake = track_wake(models, fsd, cfg)
    print("track2", flush=True)
    cough = track_cough(models, fsd, cfg)
    print("track3", flush=True)
    starss = track_starss(models, cfg)
    print("track4", flush=True)
    profile = profile_models(models, wake["calibration"], cfg)
    external = phase2()
    gates = _silent_gates(notes)
    gates.extend(gate_track1(wake, cfg.n_boot, cfg.seed))
    if not starss.get("skipped"):
        gates.extend(gate_track3(starss, cfg.n_boot, cfg.seed + 7))
    elapsed = time.perf_counter() - started
    wake_public = {key: value for key, value in wake.items() if key not in ("records", "test_rows", "calibration")}
    starss_public = {key: value for key, value in starss.items() if key not in ("same_records", "entry_flags")}
    report = {
        "seed": cfg.seed,
        "smoke": smoke,
        "elapsed_s": round(elapsed, 3),
        "bootstrap": cfg.n_boot,
        "grid_hop_s": 0.02,
        "gates": gates,
        "models": notes,
        "track1": wake_public,
        "track2": cough,
        "track3": starss_public,
        "track4": profile,
        "phase2": external,
        "n_local_fsd": fsd["n_local"],
    }
    if smoke and elapsed > 60:
        raise SystemExit(f"smoke took {elapsed:.1f}s")
    return report


def main() -> None:
    parser = argparse.ArgumentParser()
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--smoke", action="store_true")
    mode.add_argument("--full", action="store_true")
    args = parser.parse_args()
    report = run(smoke=bool(args.smoke))
    if args.smoke:
        path = "/tmp/tinyear-v2-smoke.json"
        with open(path, "w", encoding="utf-8") as handle:
            json.dump(jsonable(report), handle)
        print(json.dumps({"smoke_s": report["elapsed_s"], "path": path, "gates": report["gates"]}), flush=True)
        return
    md_path, json_path = write_full(report)
    print(json.dumps({"results": str(json_path), "markdown": str(md_path), "elapsed_s": report["elapsed_s"]}), flush=True)


if __name__ == "__main__":
    main()
