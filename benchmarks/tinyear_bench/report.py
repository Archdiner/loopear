"""Render the v2 benchmark. Gates are PASS only when the bootstrap interval clears zero."""

from __future__ import annotations

import json
from pathlib import Path

from benchmarks.tinyear_bench.grid import jsonable

HERE = Path(__file__).resolve().parent
STORE_DOCS = Path("/cursor/stores/bc-01a213ed-7a8a-7981-b509-7012340964c4/docs")
STORE_MD = STORE_DOCS / "tinyear-bench-v2.md"
STORE_JSON = STORE_DOCS / "tinyear-bench-v2.json"


def _num(value) -> str:
    if value is None:
        return "—"
    if isinstance(value, float):
        return f"{value:.4f}"
    return str(value)


def _ci(block: dict | None) -> str:
    if not block:
        return "—"
    point = _num(block.get("point"))
    if block.get("low") is None or block.get("high") is None:
        return point
    return f"{point} [{_num(block.get('low'))}, {_num(block.get('high'))}]"


def _gate_line(gate: dict) -> str:
    diff = gate.get("difference") or {}
    detail = gate.get("reason")
    if diff:
        detail = _ci(diff)
        if diff.get("pass"):
            detail += " above 0"
    return f"| {gate['name']} | {gate['result']} | {detail or ''} |"


def render(report: dict) -> str:
    lines = [
        "# TinyEar bench v2",
        "",
        "CPU only. No training and no sealed audio. Each baseline keeps its native hop, then a causal hold maps completed frames onto a shared 20 ms grid.",
        "",
        "A comparison gate passes when the 95% recording-grouped bootstrap interval of run5 minus the other score lies entirely above zero.",
        "",
        "## Gates",
        "",
        "| gate | result | detail |",
        "| --- | --- | --- |",
    ]
    for gate in report["gates"]:
        lines.append(_gate_line(gate))
    lines.extend(["", "## Models", ""])
    for name, note in report["models"].items():
        status = note.get("status", "")
        extra = note.get("reason") or ""
        if note.get("silent_nce") is not None:
            extra = f"silent NCE {note['silent_nce']:.4f} {extra}".strip()
        lines.append(f"- {name}: {status} {extra}".rstrip())
    wake = report["track1"]
    lines.extend(
        [
            "",
            "## Track 1, ego wake-up",
            "",
            "Mechanical beds, with speech, claps, knocks, and alarms mixed at the listed SNRs. Half the trials are bed-only. "
            "Unsupervised scores are spectral-subtraction flux, or the max Mahalanobis slot jump against the calibration covariance. "
            "R@FPR is the highest recall whose false-positive rate does not exceed the target, so a tie in the scores can make the operating point stricter than 5% or 1%. "
            "Probe and k-NN vectors are pooled on the same 0.6 s span for positive and negative trials. "
            f"Positives {wake.get('n_pos')}, negatives {wake.get('n_neg')}, recording groups {wake.get('n_groups')}.",
            "",
            "| model | readout | R@FPR5 | R@FPR1 | pAUC |",
            "| --- | --- | ---: | ---: | ---: |",
        ]
    )
    for name, readouts in (wake.get("pooled") or {}).items():
        for readout, metrics in readouts.items():
            lines.append(
                f"| {name} | {readout} | {_ci(metrics.get('r_at_fpr5'))} | {_ci(metrics.get('r_at_fpr1'))} | {_ci(metrics.get('pauc'))} |"
            )
    lines.extend(["", "| model | onset latency s | hit rate |", "| --- | ---: | ---: |"])
    for name, row in (wake.get("latency") or {}).items():
        lines.append(f"| {name} | {_num(row.get('latency_s'))} | {_num(row.get('hit_rate'))} |")
    lines.extend(["", "## Track 2, cough and breath", ""])
    cough = report["track2"]
    lines.append(
        "Cough and breath are low-pass filtered before the mix. "
        "The 8000 Hz condition is a 4th-order causal Butterworth. At 16 kHz its normalized cutoff is capped at 0.99, which is 7920 Hz."
    )
    lines.append("")
    if cough.get("counts"):
        lines.append(f"Recording counts: {json.dumps(cough['counts'])}")
        lines.append("")
    lines.append("| condition | model | Se@Sp95 | macro AP | k-NN AP | ECE | speech FPR |")
    lines.append("| --- | --- | ---: | ---: | ---: | ---: | ---: |")
    for condition, models in (cough.get("conditions") or {}).items():
        for name, row in models.items():
            lines.append(
                f"| {condition} | {name} | {_num(row.get('se_at_sp95'))} | {_num(row.get('macro_ap'))} | "
                f"{_num(row.get('knn_macro_ap'))} | {_num(row.get('calibration_error'))} | {_num(row.get('speech_fpr'))} |"
            )
    lines.extend(["", "## Track 3, STARSS23 counts", ""])
    starss = report["track3"]
    if starss.get("skipped"):
        lines.append(starss["skipped"])
    else:
        lines.append(
            "Channel 0, causal resample to 16 kHz. Labels come from labels/train and labels/valid. "
            "The occupancy threshold is the 99th percentile of the mechanical-bed calibration, not a fit on STARSS labels. "
            "A model that stays at count 0 therefore has a low K=0 false-trigger rate and almost no 2-to-3 recall."
        )
        lines.append("")
        lines.append("| model | exact | MAE | K=0 false trigger | same-class AUROC | 2-to-3 recall | probe AUROC | k-NN AUROC |")
        lines.append("| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |")
        for name, row in (starss.get("models") or {}).items():
            same = (row.get("same_class") or {}).get("auroc")
            lines.append(
                f"| {name} | {_num(row.get('exact_match'))} | {_num(row.get('mae'))} | {_num(row.get('k0_false_trigger'))} | "
                f"{_ci(same)} | {_num(row.get('entry_recall_200ms'))} | {_num(row.get('probe_auroc'))} | {_num(row.get('knn_auroc'))} |"
            )
        lines.append("")
        lines.append("| model | count | support | recall |")
        lines.append("| --- | --- | ---: | ---: |")
        for name, row in (starss.get("models") or {}).items():
            for label in ("0", "1", "2", "3", "4+"):
                cell = (row.get("bins") or {}).get(label) or {}
                lines.append(f"| {name} | {label} | {cell.get('support', '')} | {_num(cell.get('recall'))} |")
    lines.extend(["", "## Track 4, cost", ""])
    lines.append("| model | params | FP32 kB | INT8 kB | MMACs/s | native hop s |")
    lines.append("| --- | ---: | ---: | ---: | ---: | ---: |")
    for row in report["track4"]:
        lines.append(
            f"| {row['name']} | {row['params']} | {_num(row['fp32_kb'])} | {_num(row['int8_kb'])} | "
            f"{_num(row.get('mmacs_per_s'))} | {_num(row.get('native_hop_s'))} |"
        )
    lines.extend(["", "| model | 10 ms | 16 ms | 20 ms | 32 ms | 40 ms |", "| --- | ---: | ---: | ---: | ---: | ---: |"])
    for row in report["track4"]:
        hops = row.get("rtf") or {}
        lines.append(
            f"| {row['name']} | {_num(hops.get('10ms'))} | {_num(hops.get('16ms'))} | {_num(hops.get('20ms'))} | "
            f"{_num(hops.get('32ms'))} | {_num(hops.get('40ms'))} |"
        )
    lines.append("")
    for row in report["track4"]:
        if row.get("long_stream"):
            long = row["long_stream"]
            lines.append(
                f"- {row['name']} long stream {long.get('seconds')} s: wall {_num(long.get('wall_s'))} s, "
                f"RSS {_num(long.get('rss_mb'))} MB, peak {_num(long.get('hwm_mb'))} MB"
            )
        if row.get("slot_drift"):
            drift = row["slot_drift"]
            lines.append(
                f"- {row['name']} slot cosine minute-1 {_num(drift.get('cosine_cross_minute1'))}, "
                f"minute-10 {_num(drift.get('cosine_cross_minute10'))}, "
                f"drift {_num(drift.get('cross_drift'))}, same-slot {_num(drift.get('same_slot_cosine'))}"
            )
        if row.get("int8"):
            lines.append(f"- {row['name']} FP32 vs INT8: {json.dumps(jsonable(row['int8']))}")
    lines.append(
        "- Peak MB is the process VmHWM when that 600 s stream ends, so it includes memory from the earlier tracks."
    )
    lines.extend(["", "## Phase 2", ""])
    for name, block in report["phase2"].items():
        lines.append(f"- {name}: {block.get('status')} {block.get('reason', '')}".rstrip())
    lines.extend(["", f"Elapsed {report.get('elapsed_s')} s. Seed {report.get('seed')}.", ""])
    return "\n".join(lines)


def write_full(report: dict) -> tuple[Path, Path]:
    payload = json.dumps(jsonable(report), indent=2)
    text = render(report)
    json_path = HERE / "results.json"
    md_path = HERE / "RESULTS.md"
    json_path.write_text(payload, encoding="utf-8")
    md_path.write_text(text, encoding="utf-8")
    copied = False
    mounts = Path("/proc/mounts").read_text(encoding="utf-8")
    if "fuse.agent-store /cursor/stores" in mounts and STORE_DOCS.is_dir():
        STORE_MD.write_text(text, encoding="utf-8")
        STORE_JSON.write_text(payload, encoding="utf-8")
        copied = True
    report["store_copied"] = copied
    return md_path, json_path
