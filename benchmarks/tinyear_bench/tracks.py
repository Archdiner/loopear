"""Phase-1 tracks. Thresholds come from calibration or from the reported split, never from a sealed set."""

from __future__ import annotations

import time
from dataclasses import dataclass

import numpy as np
import torch

from benchmarks.tinyear_bench.adapters import (
    LoopEarStream,
    SpectralSubtractionFlux,
    int8_score_delta,
    load_checkpoint,
    slot_cosine,
    try_firered,
    try_mobilenet,
    try_silero,
    try_ten,
)
from benchmarks.tinyear_bench.data import (
    ALARM,
    SPEECH,
    calibration_wave,
    causal_lowpass,
    load_fsd,
    mix_event,
    phase2_manifest,
    read_fsd_slice,
    read_starss,
    safe_starss,
    split_ids,
)
from benchmarks.tinyear_bench.grid import GRID_HOP_S, hold_to_grid
from benchmarks.tinyear_bench.metrics import (
    apply_knn,
    apply_linear_probe,
    average_precision,
    expected_calibration_error,
    fit_knn,
    fit_linear_probe,
    group_bootstrap,
    metric_value,
    paired_difference,
    recall_at_fpr,
)
from loopear.d.spec import SR

SPEECH_CLASS = {0, 1}
ALARM_CLASS = {3, 11}
METRIC_NAMES = ("r_at_fpr5", "r_at_fpr1", "pauc")


@dataclass
class BenchConfig:
    seed: int = 42
    smoke: bool = False
    snrs_wake: tuple[float, ...] = (0.0, -5.0, -10.0, -20.0, -30.0)
    snrs_cough: tuple[float, ...] = (0.0, -5.0, -10.0)
    cutoffs_hz: tuple[float, ...] = (1500.0, 8000.0)
    calibration_s: float = 60.0
    n_boot: int = 1000
    profile_s: float = 600.0
    rtf_s: float = 10.0
    max_events: int = 16
    max_beds: int = 24
    max_speech: int = 12
    trial_s: float = 3.0
    event_s: float = 0.6
    onset_s: float = 1.0
    starss_limit: int | None = None
    starss_seconds: float | None = None

    @classmethod
    def build(cls, smoke: bool) -> "BenchConfig":
        if not smoke:
            return cls(smoke=False)
        return cls(
            smoke=True,
            snrs_wake=(0.0,),
            snrs_cough=(0.0,),
            cutoffs_hz=(1500.0,),
            calibration_s=2.0,
            n_boot=40,
            profile_s=2.0,
            rtf_s=2.0,
            max_events=2,
            max_beds=4,
            max_speech=2,
            starss_limit=1,
            starss_seconds=8.0,
        )


def _take(ids: set[str], cap: int, seed: int) -> list[str]:
    ordered = sorted(ids)
    rng = np.random.default_rng(seed)
    rng.shuffle(ordered)
    return [str(item) for item in ordered[:cap]]


def _window(grid_t: np.ndarray, y: int, onset: float, event_s: float) -> tuple[int, int]:
    """Scalar detection uses the event span for a positive and the whole clip for a negative."""
    if int(y) == 0:
        return 0, int(grid_t.size)
    return _same_span(grid_t, onset, event_s)


def _same_span(grid_t: np.ndarray, onset: float, event_s: float) -> tuple[int, int]:
    start = int(np.searchsorted(grid_t, onset, side="left"))
    end = int(np.searchsorted(grid_t, onset + event_s, side="right"))
    return start, max(end, min(int(grid_t.size), start + 1))


def _clip_vector(features: np.ndarray, start: int, end: int, how: str) -> np.ndarray:
    window = features[start:end]
    if window.size == 0:
        window = features[:1]
    if how == "mean":
        return window.mean(axis=0)
    return window.max(axis=0)


def _trial_score(score: np.ndarray, start: int, end: int) -> float:
    window = score[start:end]
    if window.size == 0:
        return 0.0
    return float(np.max(window))


def _latency(grid_t: np.ndarray, score: np.ndarray, onset: float, threshold: float) -> float | None:
    start = int(np.searchsorted(grid_t, onset, side="left"))
    hits = np.flatnonzero(score[start:] >= threshold)
    if hits.size == 0:
        return None
    return float(grid_t[start + int(hits[0])] - onset)


def _memory_mb() -> tuple[float, float]:
    rss = hwm = 0.0
    with open("/proc/self/status", encoding="utf-8") as handle:
        for line in handle:
            if line.startswith("VmRSS:"):
                rss = int(line.split()[1]) / 1024.0
            elif line.startswith("VmHWM:"):
                hwm = int(line.split()[1]) / 1024.0
    return rss, hwm


def build_models() -> tuple[dict, dict]:
    models: dict = {"spectral_subtraction_flux": SpectralSubtractionFlux()}
    notes: dict = {}
    for name, kind in (("run5_attn_slots", "slot"), ("run1_attn", "attention")):
        model, note = load_checkpoint(name, kind)
        notes[name] = note
        if model is not None:
            models[name] = model
    for key, loader in (
        ("silero_vad_v6", try_silero),
        ("ten_vad", try_ten),
        ("firered_vad", try_firered),
        ("mobilenet_v3", try_mobilenet),
    ):
        model, reason = loader()
        if model is None:
            notes[key] = {"status": "skipped", "reason": reason}
        else:
            models[key] = model
            notes[key] = {"status": "scored", "native_hop_s": model.native_hop_s}
    return models, notes


def _stream_rows(models: dict, trials: list[dict]) -> list[dict]:
    rows = []
    for trial in trials:
        duration = float(trial["wave"].shape[0]) / float(SR)
        row = {key: trial[key] for key in trial if key != "wave"}
        row["streams"] = {}
        for name, model in models.items():
            streamed = model.stream(trial["wave"])
            grid_t, score = hold_to_grid(streamed.times_s, streamed.score, duration)
            _grid, features = hold_to_grid(streamed.times_s, streamed.features, duration)
            _grid, count = hold_to_grid(streamed.times_s, streamed.count.astype(np.float64), duration)
            _grid, second = hold_to_grid(streamed.times_s, streamed.second, duration)
            row["streams"][name] = {
                "grid_t": grid_t,
                "score": score,
                "features": features,
                "count": np.rint(count).astype(np.int64),
                "second": second,
            }
        trial["wave"] = None
        rows.append(row)
    return rows


def _readout_records(rows: list[dict], models: dict, readouts: dict[str, dict]) -> list[dict]:
    records = []
    for row in rows:
        record = {"group": str(row["group"]), "y": np.array([int(row["y"])], dtype=np.int64)}
        for name in models:
            stream = row["streams"][name]
            start, end = _window(stream["grid_t"], int(row["y"]), float(row["onset_s"]), float(row["event_s"]))
            record[f"{name}:unsup"] = np.array([_trial_score(stream["score"], start, end)])
            span = _same_span(stream["grid_t"], float(row["onset_s"]), float(row["event_s"]))
            bundle = readouts.get(name) or {}
            for how, key in (("mean", f"{name}:probe_mean"), ("max", f"{name}:probe_max")):
                probe = bundle.get(how)
                if probe is None:
                    continue
                vector = _clip_vector(stream["features"], span[0], span[1], how)
                record[key] = np.array([float(apply_linear_probe(probe, vector.reshape(1, -1))[0])])
            knn = bundle.get("knn")
            if knn is not None:
                vector = _clip_vector(stream["features"], span[0], span[1], "mean")
                record[f"{name}:knn"] = np.array([float(apply_knn(knn, vector.reshape(1, -1))[0])])
        records.append(record)
    return records


def _fit_clip_readouts(rows: list[dict], models: dict) -> dict[str, dict]:
    fitted = {}
    for name in models:
        mean_x, max_x, labels = [], [], []
        for row in rows:
            stream = row["streams"][name]
            start, end = _same_span(stream["grid_t"], float(row["onset_s"]), float(row["event_s"]))
            mean_x.append(_clip_vector(stream["features"], start, end, "mean"))
            max_x.append(_clip_vector(stream["features"], start, end, "max"))
            labels.append(int(row["y"]))
        if len(labels) < 4:
            fitted[name] = {}
            continue
        y = np.asarray(labels, dtype=np.int64)
        fitted[name] = {
            "mean": fit_linear_probe(np.stack(mean_x), y),
            "max": fit_linear_probe(np.stack(max_x), y),
            "knn": fit_knn(np.stack(mean_x), y),
        }
    return fitted


def _summarize(records: list[dict], models: dict, n_boot: int, seed: int) -> dict:
    summary = {}
    readouts = ("unsup", "probe_mean", "probe_max", "knn")
    for name in models:
        summary[name] = {}
        for readout in readouts:
            key = f"{name}:{readout}"
            if not records or key not in records[0]:
                continue
            summary[name][readout] = {
                metric: group_bootstrap(records, key, metric, n_boot, seed + index)
                for index, metric in enumerate(METRIC_NAMES)
            }
    return summary


def _latency_block(rows: list[dict], records: list[dict], name: str) -> dict:
    key = f"{name}:unsup"
    if not records or key not in records[0]:
        return {}
    y, scores = [], []
    for record in records:
        y.append(int(record["y"][0]))
        scores.append(float(record[key][0]))
    operating = recall_at_fpr(np.asarray(y), np.asarray(scores), 0.05)
    if operating is None:
        return {}
    delays = []
    positives = 0
    for row, record in zip(rows, records):
        if int(record["y"][0]) != 1:
            continue
        positives += 1
        stream = row["streams"][name]
        delay = _latency(stream["grid_t"], stream["score"], float(row["onset_s"]), operating["threshold"])
        if delay is not None:
            delays.append(delay)
    return {
        "threshold": operating["threshold"],
        "achieved_fpr": operating["fpr"],
        "recall": operating["recall"],
        "latency_s": None if not delays else float(np.median(delays)),
        "hit_rate": (len(delays) / positives) if positives else None,
        "n_pos": positives,
    }


def _make_wake_trials(fsd: dict, cfg: BenchConfig) -> tuple[list[dict], list[dict], dict]:
    beds = {str(row["freesound_id"]): row for row in fsd["beds"]}
    train_beds, test_beds = split_ids(list(beds), cfg.seed)
    train_bed_ids = _take(train_beds, cfg.max_beds, cfg.seed + 1)
    test_bed_ids = _take(test_beds, cfg.max_beds, cfg.seed + 2)
    cache: dict[tuple[int, int], np.ndarray | None] = {}
    trial_n = int(cfg.trial_s * SR)
    event_n = int(cfg.event_s * SR)
    onset = int(cfg.onset_s * SR)

    def clip(row: dict, n_samples: int) -> np.ndarray | None:
        key = (int(row["freesound_id"]), n_samples)
        if key not in cache:
            cache[key] = read_fsd_slice(row, n_samples)
        audio = cache[key]
        return None if audio is None else audio.copy()

    train_rows: list[dict] = []
    test_rows: list[dict] = []
    support = {}
    for class_index, (class_name, _labels) in enumerate(
        (("speech", SPEECH), ("clap", None), ("knock", None), ("alarm", ALARM))
    ):
        pool = {str(row["freesound_id"]): row for row in fsd["events"][class_name]}
        train_ids, test_ids = split_ids(list(pool), cfg.seed + 10 + class_index)
        chosen = {
            "train": _take(train_ids, cfg.max_events, cfg.seed + 20 + class_index),
            "test": _take(test_ids, cfg.max_events, cfg.seed + 30 + class_index),
        }
        support[class_name] = {split: len(ids) for split, ids in chosen.items()}
        bed_ids = {"train": train_bed_ids, "test": test_bed_ids}
        for split, dest in (("train", train_rows), ("test", test_rows)):
            usable_beds = []
            for bed_id in bed_ids[split]:
                audio = clip(beds[bed_id], trial_n)
                if audio is not None:
                    usable_beds.append((bed_id, audio))
            if not usable_beds:
                continue
            built = 0
            for event_index, event_id in enumerate(chosen[split]):
                event = clip(pool[event_id], event_n)
                if event is None:
                    continue
                bed_id, bed = usable_beds[event_index % len(usable_beds)]
                for snr in cfg.snrs_wake:
                    dest.append(
                        {
                            "wave": mix_event(bed, event, onset, float(snr)),
                            "y": 1,
                            "group": event_id,
                            "onset_s": cfg.onset_s,
                            "event_s": cfg.event_s,
                            "snr": float(snr),
                            "event_class": class_name,
                            "split": split,
                        }
                    )
                    dest.append(
                        {
                            "wave": bed.copy(),
                            "y": 0,
                            "group": bed_id,
                            "onset_s": cfg.onset_s,
                            "event_s": cfg.event_s,
                            "snr": float(snr),
                            "event_class": class_name,
                            "split": split,
                        }
                    )
                built += 1
            support[class_name][f"{split}_built"] = built
    cal_rows = [beds[item] for item in train_bed_ids]
    wave, meta = calibration_wave(cal_rows, cfg.calibration_s)
    return train_rows, test_rows, {"beds_train": train_bed_ids, "beds_test": test_bed_ids, "classes": support, "calibration": meta}, wave


def track_wake(models: dict, fsd: dict, cfg: BenchConfig) -> dict:
    train_trials, test_trials, support, calibration = _make_wake_trials(fsd, cfg)
    for model in models.values():
        model.calibrate(calibration)
    train_rows = _stream_rows(models, train_trials)
    test_rows = _stream_rows(models, test_trials)
    readouts = _fit_clip_readouts(train_rows, models)
    records = _readout_records(test_rows, models, readouts)
    pooled = _summarize(records, models, cfg.n_boot, cfg.seed)
    per_snr = {}
    for snr in cfg.snrs_wake:
        chosen = [record for record, row in zip(records, test_rows) if row["snr"] == float(snr)]
        per_snr[str(snr)] = _summarize(chosen, models, cfg.n_boot, cfg.seed + int(abs(snr)))
    latency = {name: _latency_block(test_rows, records, name) for name in models}
    n_pos = sum(int(row["y"]) == 1 for row in test_rows)
    n_neg = sum(int(row["y"]) == 0 for row in test_rows)
    return {
        "support": support,
        "n_pos": n_pos,
        "n_neg": n_neg,
        "n_groups": len({row["group"] for row in test_rows}),
        "pooled": pooled,
        "per_snr": per_snr,
        "latency": latency,
        "records": records,
        "test_rows": test_rows,
        "calibration": calibration,
    }


def _frame_mixtures(fsd: dict, cfg: BenchConfig) -> tuple[list[dict], list[dict]]:
    beds = {str(row["freesound_id"]): row for row in fsd["beds"]}
    _train_beds, test_beds = split_ids(list(beds), cfg.seed)
    train_bed_ids = _take(_train_beds, cfg.max_beds, cfg.seed + 3)
    test_bed_ids = _take(test_beds, cfg.max_beds, cfg.seed + 4)
    pools = {
        "cough": {str(row["freesound_id"]): row for row in fsd["cough"]},
        "breath": {str(row["freesound_id"]): row for row in fsd["breath"]},
        "speech": {str(row["freesound_id"]): row for row in fsd["speech"]},
    }
    chosen = {}
    for index, name in enumerate(("cough", "breath", "speech")):
        train_ids, test_ids = split_ids(list(pools[name]), cfg.seed + 40 + index)
        cap = cfg.max_speech if name == "speech" else cfg.max_events
        chosen[name] = {
            "train": _take(train_ids, cap, cfg.seed + 50 + index),
            "test": _take(test_ids, cap, cfg.seed + 60 + index),
            "rows": pools[name],
        }
    trial_n = int(cfg.trial_s * SR)
    event_n = int(cfg.event_s * SR)
    onset = int(cfg.onset_s * SR)
    cache: dict[tuple[int, int], np.ndarray | None] = {}

    def clip(row: dict, n_samples: int) -> np.ndarray | None:
        key = (int(row["freesound_id"]), n_samples)
        if key not in cache:
            cache[key] = read_fsd_slice(row, n_samples)
        audio = cache[key]
        return None if audio is None else audio.copy()

    def build(split: str) -> list[dict]:
        bed_ids = train_bed_ids if split == "train" else test_bed_ids
        beds_audio = []
        for bed_id in bed_ids:
            audio = clip(beds[bed_id], trial_n)
            if audio is not None:
                beds_audio.append((bed_id, audio))
        if not beds_audio:
            return []
        built = []
        for class_name in ("cough", "breath"):
            for index, event_id in enumerate(chosen[class_name][split]):
                event = clip(chosen[class_name]["rows"][event_id], event_n)
                if event is None:
                    continue
                bed_id, bed = beds_audio[index % len(beds_audio)]
                for cutoff in cfg.cutoffs_hz:
                    for snr in cfg.snrs_cough:
                        mixed = causal_lowpass(mix_event(bed, event, onset, float(snr)), float(cutoff))
                        built.append(
                            {
                                "wave": mixed,
                                "kind": class_name,
                                "group": event_id,
                                "split": split,
                                "cutoff": float(cutoff),
                                "snr": float(snr),
                                "onset": onset,
                                "event_n": event_n,
                            }
                        )
                        built.append(
                            {
                                "wave": causal_lowpass(bed.copy(), float(cutoff)),
                                "kind": "negative",
                                "group": bed_id,
                                "split": split,
                                "cutoff": float(cutoff),
                                "snr": float(snr),
                                "onset": onset,
                                "event_n": event_n,
                            }
                        )
        for index, speech_id in enumerate(chosen["speech"][split]):
            talk = clip(chosen["speech"]["rows"][speech_id], trial_n)
            if talk is None:
                continue
            _bed_id, bed = beds_audio[index % len(beds_audio)]
            for cutoff in cfg.cutoffs_hz:
                for snr in cfg.snrs_cough:
                    built.append(
                        {
                            "wave": causal_lowpass(mix_event(bed, talk[:event_n], onset, float(snr)), float(cutoff)),
                            "kind": "speech",
                            "group": speech_id,
                            "split": split,
                            "cutoff": float(cutoff),
                            "snr": float(snr),
                            "onset": onset,
                            "event_n": event_n,
                        }
                    )
        return built

    return build("train"), build("test"), chosen


def _frame_labels(row: dict, n_bins: int, grid_t: np.ndarray) -> np.ndarray:
    labels = np.zeros(n_bins, dtype=np.int64)
    if row["kind"] not in ("cough", "breath", "speech"):
        return labels
    onset_s = row["onset"] / float(SR)
    end_s = (row["onset"] + row["event_n"]) / float(SR)
    start = int(np.searchsorted(grid_t, onset_s, side="left"))
    end = int(np.searchsorted(grid_t, end_s, side="right"))
    labels[start:end] = 1
    return labels


def track_cough(models: dict, fsd: dict, cfg: BenchConfig) -> dict:
    train_trials, test_trials, chosen = _frame_mixtures(fsd, cfg)
    train_rows = _stream_rows(models, train_trials)
    test_rows = _stream_rows(models, test_trials)
    conditions = {}
    for cutoff in cfg.cutoffs_hz:
        for snr in cfg.snrs_cough:
            key = f"{cutoff:g}Hz_{snr:g}dB"
            train_sel = [row for row in train_rows if row["cutoff"] == float(cutoff) and row["snr"] == float(snr)]
            test_sel = [row for row in test_rows if row["cutoff"] == float(cutoff) and row["snr"] == float(snr)]
            conditions[key] = _cough_condition(train_sel, test_sel, models, cfg)
    return {
        "conditions": conditions,
        "counts": {name: {split: len(ids) for split, ids in chosen[name].items() if split in ("train", "test")} for name in chosen},
    }


def _cough_condition(train_rows: list[dict], test_rows: list[dict], models: dict, cfg: BenchConfig) -> dict:
    out = {}
    for name in models:
        train_x, train_y = _collect_frames(train_rows, name, ("cough", "breath", "negative"))
        records = []
        for row in test_rows:
            if row["kind"] not in ("cough", "breath", "negative", "speech") or name not in row["streams"]:
                continue
            stream = row["streams"][name]
            records.append(
                {
                    "group": row["group"],
                    "y": _frame_labels(row, int(stream["score"].size), stream["grid_t"]),
                    "score": stream["score"],
                    "kind": row["kind"],
                }
            )
        target_records = [
            {"group": row["group"], "y": row["y"], "unsup": row["score"]}
            for row in records
            if row["kind"] in ("cough", "breath", "negative")
        ]
        summary = {
            metric: group_bootstrap(target_records, "unsup", metric, cfg.n_boot, cfg.seed)
            for metric in METRIC_NAMES
        }
        y_all, s_all = _concat_kind(records, ("cough", "breath", "negative"))
        operating = recall_at_fpr(y_all, s_all, 0.05)
        speech_y, speech_s = _concat_kind(records, ("speech",))
        speech_fpr = None
        if operating is not None and np.any(speech_y == 1):
            speech_fpr = float(np.mean(speech_s[speech_y == 1] >= operating["threshold"]))
        macro = _macro_ap(records, name)
        probe = fit_linear_probe(*_subsample(*_collect_frames(train_rows, name, ("cough", "breath", "negative")), cfg.seed))
        knn = fit_knn(*_subsample(*_collect_frames(train_rows, name, ("cough", "breath", "negative")), cfg.seed + 1))
        probe_metrics = _apply_frame_model(test_rows, name, probe, knn, cfg)
        out[name] = {
            "unsup": summary,
            "se_at_sp95": None if operating is None else operating["recall"],
            "speech_fpr": speech_fpr,
            "macro_ap": macro,
            "probe": probe_metrics.get("probe"),
            "knn_macro_ap": probe_metrics.get("knn_macro_ap"),
            "calibration_error": probe_metrics.get("ece"),
            "n_target_clips": sum(row["kind"] in ("cough", "breath") for row in test_rows),
            "n_negative_clips": sum(row["kind"] == "negative" for row in test_rows),
        }
    return out


def _collect_frames(rows: list[dict], name: str, kinds: tuple[str, ...]) -> tuple[np.ndarray, np.ndarray]:
    xs, ys = [], []
    for row in rows:
        if row["kind"] not in kinds or name not in row["streams"]:
            continue
        stream = row["streams"][name]
        labels = _frame_labels(row, int(stream["features"].shape[0]), stream["grid_t"])
        xs.append(stream["features"])
        ys.append(labels)
    if not xs:
        return np.zeros((0, 1)), np.zeros(0, dtype=np.int64)
    return np.concatenate(xs, axis=0), np.concatenate(ys, axis=0)


def _subsample(features: np.ndarray, labels: np.ndarray, seed: int, cap: int = 2000):
    if features.shape[0] <= cap:
        return features, labels
    rng = np.random.default_rng(seed)
    pick = rng.choice(features.shape[0], size=cap, replace=False)
    return features[pick], labels[pick]


def _concat_kind(records: list[dict], kinds: tuple[str, ...]) -> tuple[np.ndarray, np.ndarray]:
    ys, ss = [], []
    for row in records:
        if row["kind"] not in kinds:
            continue
        ys.append(row["y"])
        ss.append(row["score"])
    if not ys:
        return np.zeros(0, dtype=np.int64), np.zeros(0, dtype=np.float64)
    return np.concatenate(ys), np.concatenate(ss)


def _macro_ap(records: list[dict], name: str) -> float | None:
    del name
    aps = []
    for kind in ("cough", "breath"):
        y, scores = _concat_kind(records, (kind, "negative"))
        # Frames of the other target class are not negatives for this class.
        value = average_precision(y, scores)
        if value is not None:
            aps.append(value)
    if not aps:
        return None
    return float(np.mean(aps))


def _apply_frame_model(rows: list[dict], name: str, probe, knn, cfg: BenchConfig) -> dict:
    if probe is None and knn is None:
        return {}
    records = []
    ece_y, ece_p = [], []
    for row in rows:
        if row["kind"] not in ("cough", "breath", "negative"):
            continue
        stream = row["streams"][name]
        labels = _frame_labels(row, int(stream["score"].size), stream["grid_t"])
        record = {"group": row["group"], "y": labels, "kind": row["kind"]}
        if probe is not None:
            probs = apply_linear_probe(probe, stream["features"])
            record["probe"] = probs
            ece_y.append(labels)
            ece_p.append(probs)
        if knn is not None:
            record["knn"] = apply_knn(knn, stream["features"])
        records.append(record)
    knn_macro = None
    if knn is not None:
        aps = []
        for kind in ("cough", "breath"):
            chosen = [row for row in records if row["kind"] in (kind, "negative")]
            if not chosen or "knn" not in chosen[0]:
                continue
            y = np.concatenate([row["y"] for row in chosen])
            s = np.concatenate([row["knn"] for row in chosen])
            value = average_precision(y, s)
            if value is not None:
                aps.append(value)
        knn_macro = None if not aps else float(np.mean(aps))
    ece = None
    if ece_y:
        ece = expected_calibration_error(np.concatenate(ece_y), np.concatenate(ece_p))
    return {"knn_macro_ap": knn_macro, "ece": ece, "probe": {"ece": ece}}


def _starss_counts(active: dict[int, list[tuple[int, int]]], n_frames: int) -> list[dict]:
    rows = []
    previous_ids: set[int] = set()
    previous_n = 0
    for frame in range(n_frames):
        sources: dict[int, int] = {}
        for cls, src in active.get(frame, []):
            sources[int(src)] = int(cls)
        by: dict[int, set[int]] = {}
        for src, cls in sources.items():
            by.setdefault(cls, set()).add(src)
        n_sources = len(sources)
        interesting = SPEECH_CLASS | ALARM_CLASS
        twos = [cls for cls in interesting if len(by.get(cls, ())) == 2]
        ones = [cls for cls in interesting if len(by.get(cls, ())) == 1]
        more = [cls for cls in interesting if len(by.get(cls, ())) > 2]
        if twos:
            same = 1
        elif ones and not more:
            same = 0
        else:
            same = None
        entry = bool(previous_n == 2 and n_sources == 3 and set(sources) - previous_ids)
        rows.append(
            {
                "frame": frame,
                "count": 4 if n_sources >= 4 else n_sources,
                "same": same,
                "entry": entry,
                "family": "speech" if any(cls in SPEECH_CLASS for cls in twos or ones) else "alarm",
            }
        )
        previous_ids = set(sources)
        previous_n = n_sources
    return rows


def _label_decision(grid_t: np.ndarray, values: np.ndarray, frame: int):
    lo = frame * 0.1
    hi = (frame + 1) * 0.1
    index = np.flatnonzero((grid_t > lo) & (grid_t <= hi))
    if index.size == 0:
        return None
    return values[int(index[-1])]


def track_starss(models: dict, cfg: BenchConfig) -> dict:
    items = safe_starss()
    if not items:
        return {"skipped": "no STARSS train or valid audio outside the sealed test labels"}
    train_ids, test_ids = split_ids([item["id"] for item in items], cfg.seed)
    if cfg.starss_limit is not None:
        test_ids = set(sorted(test_ids)[: cfg.starss_limit])
        train_ids = set(sorted(train_ids)[: cfg.starss_limit])
    files = []
    for item in items:
        if item["id"] not in train_ids and item["id"] not in test_ids:
            continue
        audio, active = read_starss(item, cfg.starss_seconds)
        last = max(active) if active else 0
        if cfg.starss_seconds is not None:
            last = min(last, int(cfg.starss_seconds / 0.1))
        labels = _starss_counts(active, last + 1)
        files.append({"id": item["id"], "split": "train" if item["id"] in train_ids else "test", "wave": audio, "labels": labels})
        print(f"starss {item['id']} {audio.shape[0] / SR:.1f}s", flush=True)
    streamed = _stream_rows(models, [{"wave": item["wave"], "group": item["id"], "split": item["split"], "labels": item["labels"], "y": 0, "onset_s": 0.0, "event_s": 0.0, "snr": None, "event_class": "starss"} for item in files])
    # _stream_rows keeps non-wave fields, including labels
    return _score_starss(streamed, models, cfg)


def _score_starss(rows: list[dict], models: dict, cfg: BenchConfig) -> dict:
    test_rows = [row for row in rows if row["split"] == "test"]
    train_rows = [row for row in rows if row["split"] == "train"]
    report = {"n_train": len(train_rows), "n_test": len(test_rows), "models": {}}
    for name in models:
        count_true, count_pred = [], []
        k0_hit, k0_n = 0, 0
        same_records = []
        entries = []
        train_x, train_y = [], []
        for row in train_rows:
            _extend_starss_arrays(row, name, count_true=None, count_pred=None, same_records=None, entries=None, train_x=train_x, train_y=train_y, fit=True)
        probe = fit_linear_probe(*_subsample(np.stack(train_x), np.asarray(train_y), cfg.seed)) if train_x else None
        knn = fit_knn(*_subsample(np.stack(train_x), np.asarray(train_y), cfg.seed)) if train_x else None
        probe_records = []
        for row in test_rows:
            stats = _extend_starss_arrays(
                row, name, count_true=count_true, count_pred=count_pred, same_records=same_records, entries=entries, train_x=None, train_y=None, fit=False, probe=probe, knn=knn, probe_records=probe_records
            )
            k0_hit += stats["k0_hit"]
            k0_n += stats["k0_n"]
        true = np.asarray(count_true, dtype=np.int64)
        pred = np.asarray(count_pred, dtype=np.int64)
        bins = {}
        for bin_id in (0, 1, 2, 3, 4):
            mask = true == bin_id
            bins[str(bin_id if bin_id < 4 else "4+")] = {
                "support": int(mask.sum()),
                "recall": None if not mask.any() else float(np.mean(pred[mask] == bin_id)),
            }
        same_summary = {
            metric: group_bootstrap(same_records, "unsup", metric if metric != "pauc" else "pauc", cfg.n_boot, cfg.seed)
            for metric in ("auroc", "r_at_fpr5", "r_at_fpr1", "pauc")
        }
        # group_bootstrap metric names are fixed; auroc is supported
        entry_rate = None if not entries else float(np.mean(entries))
        report["models"][name] = {
            "exact_match": None if true.size == 0 else float(np.mean(true == pred)),
            "mae": None if true.size == 0 else float(np.mean(np.abs(true - pred))),
            "bins": bins,
            "k0_false_trigger": None if k0_n == 0 else float(k0_hit / k0_n),
            "k0_frames": k0_n,
            "same_class": same_summary,
            "same_class_support": len(same_records),
            "entry_recall_200ms": entry_rate,
            "entry_support": len(entries),
            "probe_auroc": metric_value(probe_records, "probe", "auroc") if probe_records and "probe" in probe_records[0] else None,
            "knn_auroc": metric_value(probe_records, "knn", "auroc") if probe_records and "knn" in probe_records[0] else None,
        }
    report["test_ids"] = [row["group"] for row in test_rows]
    report["same_records"] = {
        name: _same_records_for_gate(rows, name) for name in models
    }
    report["entry_flags"] = {name: _entry_flags(rows, name) for name in models}
    return report


def _same_records_for_gate(rows: list[dict], name: str) -> list[dict]:
    records = []
    for row in rows:
        if row["split"] != "test":
            continue
        stream = row["streams"][name]
        for label in row["labels"]:
            if label["same"] is None:
                continue
            value = _label_decision(stream["grid_t"], stream["second"], label["frame"])
            if value is None:
                continue
            records.append(
                {
                    "group": row["group"],
                    "frame": int(label["frame"]),
                    "y": np.array([label["same"]]),
                    "unsup": np.array([float(value)]),
                }
            )
    return records


def _entry_flags(rows: list[dict], name: str) -> list[dict]:
    flags = []
    for row in rows:
        if row["split"] != "test":
            continue
        stream = row["streams"][name]
        for label in row["labels"]:
            if not label["entry"]:
                continue
            t = label["frame"] * 0.1
            before = np.flatnonzero(stream["grid_t"] <= t)
            window = np.flatnonzero((stream["grid_t"] >= t) & (stream["grid_t"] <= t + 0.2))
            if window.size == 0:
                hit = 0
            else:
                prior = 0 if before.size == 0 else int(stream["count"][int(before[-1])])
                hit = int(prior < 3 and np.any(stream["count"][window] >= 3))
            flags.append(
                {
                    "group": row["group"],
                    "frame": int(label["frame"]),
                    "y": np.array([1]),
                    "hit": np.array([hit], dtype=np.float64),
                }
            )
    return flags


def _extend_starss_arrays(row, name, count_true, count_pred, same_records, entries, train_x, train_y, fit: bool, probe=None, knn=None, probe_records=None):
    stream = row["streams"][name]
    k0_hit = k0_n = 0
    for label in row["labels"]:
        decision_count = _label_decision(stream["grid_t"], stream["count"].astype(np.float64), label["frame"])
        decision_second = _label_decision(stream["grid_t"], stream["second"], label["frame"])
        decision_feat = _label_decision(stream["grid_t"], stream["features"], label["frame"])
        if decision_count is None or decision_feat is None:
            continue
        pred = int(np.rint(decision_count))
        pred = min(max(pred, 0), 4)
        if fit:
            if label["same"] is not None:
                train_x.append(np.asarray(decision_feat, dtype=np.float64))
                train_y.append(int(label["same"]))
            continue
        count_true.append(int(label["count"]))
        count_pred.append(pred)
        if int(label["count"]) == 0:
            k0_n += 1
            k0_hit += int(pred > 0)
        if label["same"] is not None and same_records is not None and decision_second is not None:
            record = {"group": row["group"], "y": np.array([int(label["same"])]), "unsup": np.array([float(decision_second)])}
            if probe is not None:
                record["probe"] = np.array([float(apply_linear_probe(probe, np.asarray(decision_feat).reshape(1, -1))[0])])
            if knn is not None:
                record["knn"] = np.array([float(apply_knn(knn, np.asarray(decision_feat).reshape(1, -1))[0])])
            same_records.append(record)
            if probe_records is not None and ("probe" in record or "knn" in record):
                probe_records.append(record)
        if label["entry"] and entries is not None:
            t = label["frame"] * 0.1
            before = np.flatnonzero(stream["grid_t"] <= t)
            window = np.flatnonzero((stream["grid_t"] >= t) & (stream["grid_t"] <= t + 0.2))
            prior = 0 if before.size == 0 else int(stream["count"][int(before[-1])])
            hit = 0 if window.size == 0 else int(prior < 3 and np.any(stream["count"][window] >= 3))
            entries.append(hit)
    return {"k0_hit": k0_hit, "k0_n": k0_n}


def profile_models(models: dict, calibration: np.ndarray, cfg: BenchConfig) -> list[dict]:
    rows = []
    bed = np.asarray(calibration, dtype=np.float32)
    if bed.size < int(cfg.rtf_s * SR):
        repeats = int(np.ceil(int(cfg.rtf_s * SR) / float(bed.size)))
        bed = np.tile(bed, repeats)
    for name, model in models.items():
        rows.append(_profile_one(name, model, bed, cfg))
    return rows


def _profile_one(name: str, model, bed: np.ndarray, cfg: BenchConfig) -> dict:
    params = 0
    encoder = getattr(model, "encoder", None)
    if encoder is not None:
        params = sum(int(param.numel()) for param in encoder.parameters())
    hops = {label: None for label in ("10ms", "16ms", "20ms", "32ms", "40ms")}
    if isinstance(model, SpectralSubtractionFlux):
        for hop in (0.010, 0.016, 0.020, 0.032):
            hops[f"{hop * 1000:.0f}ms"] = _rtf(lambda hop=hop: _spectral_hop(bed, hop, cfg.rtf_s), cfg.rtf_s)
    else:
        native = float(getattr(model, "native_hop_s", 0.040))
        measured = _rtf(lambda: model.stream(bed[: int(cfg.rtf_s * SR)]), cfg.rtf_s)
        hops[f"{native * 1000:.0f}ms"] = measured
    long = None
    drift = None
    if cfg.profile_s >= 60 and isinstance(model, LoopEarStream) and model.kind == "slot":
        long, drift = _long_slot(model, bed, cfg.profile_s)
    elif cfg.profile_s >= 60:
        long = _long_rss(model, bed, cfg.profile_s)
    delta = None
    if isinstance(model, LoopEarStream):
        delta = int8_score_delta(model, bed[: int(min(cfg.rtf_s, 4.0) * SR)])
    mmacs = _mmacs(model, bed[: int(min(cfg.rtf_s, 4.0) * SR)])
    return {
        "name": name,
        "params": params,
        "fp32_kb": params * 4 / 1024.0,
        "int8_kb": params / 1024.0,
        "mmacs_per_s": mmacs,
        "native_hop_s": getattr(model, "native_hop_s", GRID_HOP_S),
        "rtf": hops,
        "long_stream": long,
        "slot_drift": drift,
        "int8": delta,
    }


def _spectral_hop(bed: np.ndarray, hop_s: float, seconds: float) -> None:
    model = SpectralSubtractionFlux(hop_s=hop_s)
    model.calibrate(bed[: int(2 * SR)])
    model.stream(bed[: int(seconds * SR)])


def _rtf(fn, seconds: float) -> float:
    previous = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        fn()
        started = time.perf_counter()
        fn()
        elapsed = time.perf_counter() - started
    finally:
        torch.set_num_threads(previous)
    return float(elapsed / seconds)


def _long_rss(model, bed: np.ndarray, seconds: float) -> dict:
    repeats = int(np.ceil(seconds * SR / float(bed.size)))
    wave = np.tile(bed, repeats)[: int(seconds * SR)]
    before, hwm_before = _memory_mb()
    previous = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        started = time.perf_counter()
        model.stream(wave)
        elapsed = time.perf_counter() - started
    finally:
        torch.set_num_threads(previous)
    rss, hwm = _memory_mb()
    return {"seconds": seconds, "wall_s": elapsed, "rss_mb": rss, "hwm_mb": hwm, "rss_before_mb": before, "hwm_before_mb": hwm_before}


def _long_slot(model: LoopEarStream, bed: np.ndarray, seconds: float) -> tuple[dict, dict]:
    repeats = int(np.ceil(seconds * SR / float(bed.size)))
    wave = np.tile(bed, repeats)[: int(seconds * SR)]
    before, hwm_before = _memory_mb()
    previous = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        started = time.perf_counter()
        streamed = model.stream(wave)
        elapsed = time.perf_counter() - started
    finally:
        torch.set_num_threads(previous)
    rss, hwm = _memory_mb()
    long = {"seconds": seconds, "wall_s": elapsed, "rss_mb": rss, "hwm_mb": hwm, "rss_before_mb": before, "hwm_before_mb": hwm_before}
    drift = {"status": "no slot states"}
    if streamed.slots is not None and streamed.times_s.size:
        at_60 = int(np.searchsorted(streamed.times_s, 60.0, side="left"))
        at_600 = int(np.searchsorted(streamed.times_s, min(600.0, streamed.times_s[-1]), side="left"))
        at_60 = min(at_60, streamed.slots.shape[0] - 1)
        at_600 = min(at_600, streamed.slots.shape[0] - 1)
        first = streamed.slots[at_60]
        second = streamed.slots[at_600]
        same = float(np.mean(np.sum(first * second, axis=-1) / (np.linalg.norm(first, axis=-1) * np.linalg.norm(second, axis=-1) + 1e-8)))
        drift = {
            "cosine_cross_minute1": slot_cosine(first),
            "cosine_cross_minute10": slot_cosine(second),
            "cross_drift": slot_cosine(second) - slot_cosine(first),
            "same_slot_cosine": same,
            "t_minute1_s": float(streamed.times_s[at_60]),
            "t_minute10_s": float(streamed.times_s[at_600]),
        }
    return long, drift


def _mmacs(model, wave: np.ndarray) -> float | None:
    if not hasattr(model, "encoder"):
        return None
    try:
        from torch.utils.flop_counter import FlopCounterMode
    except ImportError:
        return None
    try:
        with FlopCounterMode(display=False) as counter:
            model.stream(wave)
        flops = float(counter.get_total_flops())
    except Exception:
        return None
    if flops <= 0:
        return None
    seconds = float(np.asarray(wave).size) / float(SR)
    return (flops / 2.0) / 1.0e6 / seconds


def phase2() -> dict:
    manifest = phase2_manifest()
    for name, block in manifest.items():
        if block["status"] != "ready":
            block["evaluation"] = "skipped"
            continue
        train, test = split_ids(block["sessions"], 42)
        block["evaluation"] = "ready"
        block["session_split"] = {"train": sorted(train), "test": sorted(test)}
        block.pop("clips", None)
    return manifest


def gate_track1(track: dict, n_boot: int, seed: int) -> list[dict]:
    records = track.get("records") or []
    gates = []
    for other, label in (
        ("spectral_subtraction_flux", "track1 run5 beats spectral subtraction on R@FPR5"),
        ("run1_attn", "track1 run5 beats run1_attn on R@FPR5"),
    ):
        left = "run5_attn_slots:unsup"
        right = f"{other}:unsup"
        if not records or left not in records[0] or right not in records[0]:
            missing = []
            if not records or left not in records[0]:
                missing.append("run5_attn_slots")
            if not records or right not in records[0]:
                missing.append(other)
            gates.append({"name": label, "result": "FAIL", "reason": f"{', '.join(missing)} was not scored"})
            continue
        diff = paired_difference(records, left, right, "r_at_fpr5", n_boot, seed)
        gates.append({"name": label, "result": "PASS" if diff["pass"] else "FAIL", "difference": diff})
    return gates


def _merge_keyed(left_rows: list[dict], right_rows: list[dict], value_key: str) -> list[dict]:
    right = {(str(row["group"]), int(row["frame"])): row for row in right_rows}
    merged = []
    for left in left_rows:
        other = right.get((str(left["group"]), int(left["frame"])))
        if other is None:
            continue
        merged.append(
            {
                "group": left["group"],
                "y": left["y"],
                "run5": left[value_key],
                "run1": other[value_key],
            }
        )
    return merged


def gate_track3(track: dict, n_boot: int, seed: int) -> list[dict]:
    gates = []
    same = track.get("same_records") or {}
    if "run5_attn_slots" not in same or "run1_attn" not in same:
        missing = "run5_attn_slots" if "run5_attn_slots" not in same else "run1_attn"
        gates.append({"name": "track3 run5 beats run1 on same-class overlap", "result": "FAIL", "reason": f"{missing} was not scored"})
    else:
        merged = _merge_keyed(same["run5_attn_slots"], same["run1_attn"], "unsup")
        diff = paired_difference(merged, "run5", "run1", "auroc", n_boot, seed) if merged else {"pass": False, "point": None}
        gates.append({"name": "track3 run5 beats run1 on same-class overlap", "result": "PASS" if diff.get("pass") else "FAIL", "difference": diff})
    entries = track.get("entry_flags") or {}
    if "run5_attn_slots" not in entries or "run1_attn" not in entries:
        missing = "run5_attn_slots" if "run5_attn_slots" not in entries else "run1_attn"
        gates.append({"name": "track3 run5 beats run1 on 2-to-3 entry", "result": "FAIL", "reason": f"{missing} was not scored"})
    else:
        merged = _merge_keyed(entries["run5_attn_slots"], entries["run1_attn"], "hit")
        if not merged:
            gates.append({"name": "track3 run5 beats run1 on 2-to-3 entry", "result": "FAIL", "reason": "no 2-to-3 entries in the test recordings"})
        else:
            # Recall is the mean hit. Compare the grouped means with the same bootstrap.
            diff = _paired_mean(merged, n_boot, seed)
            gates.append({"name": "track3 run5 beats run1 on 2-to-3 entry", "result": "PASS" if diff["pass"] else "FAIL", "difference": diff})
    return gates


def _paired_mean(records: list[dict], n_boot: int, seed: int) -> dict:
    def mean_of(rows, key):
        if not rows:
            return None
        return float(np.mean([float(row[key][0]) for row in rows]))

    point_left = mean_of(records, "run5")
    point_right = mean_of(records, "run1")
    if point_left is None or point_right is None:
        return {"point": None, "low": None, "high": None, "pass": False}
    groups = sorted({row["group"] for row in records})
    by = {group: [] for group in groups}
    for row in records:
        by[row["group"]].append(row)
    point = point_left - point_right
    if len(groups) < 2:
        return {"point": point, "low": None, "high": None, "pass": False, "n": 0}
    rng = np.random.default_rng(seed)
    samples = []
    draws = rng.integers(0, len(groups), size=(n_boot, len(groups)))
    for draw in draws:
        bag = []
        for index in draw:
            bag.extend(by[groups[int(index)]])
        samples.append(mean_of(bag, "run5") - mean_of(bag, "run1"))
    low, high = np.percentile(samples, [2.5, 97.5])
    return {"point": point, "low": float(low), "high": float(high), "n": len(samples), "pass": bool(low > 0.0)}
