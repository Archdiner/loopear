import argparse
import gc
import json
import os
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

import torch

from loopear.d.causal import chance_nce_combined, make_order_negative, read_crop_waveform
from loopear.d.diagnostics import cpu_seconds, hours, peak_rss_gb
from loopear.d.esc50_stress import load_esc50_train, score_esc50_ood
from loopear.d.frontend import build_mel, load_frontend_config, normalize_logmel, waveform_logmel
from loopear.d.fsd import MelCache, assert_train_rows, audio_path, items_for, load_manifest, sha256_of_ids
from loopear.d.loop import capture_rng, set_lr
from loopear.d.slot import (
    SLOT_ENCODER_PARAMS,
    SlotLoopEar,
    mix_selected_waveforms,
    mix_selection,
    slot_predictive_nce,
    slot_step_loss,
    slot_teacher_stats,
    zero_mel_slot_nce,
)
from loopear.d.spec import GRAD_CLIP, LR, N_FRAMES, PATCH_FRAMES, SEED, WEIGHT_DECAY, ema_at, lr_at
from loopear.harness import SpendLedger, write_result_json
from loopear.losses import set_seed
from safetensors.torch import save_file


ROOT = Path(__file__).resolve().parent.parent
H20_ID_SHA = "13c22b307322c88c09710b953c706b9432f800c21ff90bed834bd4eed82bf017"
FRONTEND_SHA = "defe151b53153cf1fd125668569d24e4da3a138ec8eedb1a9875c90e30b2570c"
CHECKPOINT_STEPS = (10000, 20000)
STEM = "loopear_dslot_orderhead_h20_20000"
PR5_FRAME_AP = 0.3355
PR5_ONSET_LIFT = 0.3426
PR6_TAG_AP = 0.1820
CHANCE_NCE = 4.290365606110113
FORBIDDEN_STEMS = (
    "loopear_dc_notime_h20_1000",
    "loopear_dc_h20_5000",
    "loopear_dcp_h20_5000",
    "loopear_dc_splice_h20_5000",
    "loopear_dc_ordergap_h20_5000",
    "loopear_dc_orderhead_h20_20000",
    "loopear_dcp_orderhead_h20_20000",
    "loopear_plt_h20_global_5000",
    "loopear_d_h20_global_5000",
)
FINITE_KEYS = (
    "loss",
    "loss_nce",
    "loss_order",
    "loss_slot_mix",
    "loss_div",
    "mean_slot_cosine",
    "loss_var",
)
_PREFETCH: subprocess.Popen | None = None


class Order:
    def __init__(self, n_items: int, batch: int, seed: int) -> None:
        if n_items < batch:
            raise ValueError(f"dataset {n_items} is smaller than batch {batch}")
        self.n_items = n_items
        self.batch = batch
        self.order_gen = torch.Generator().manual_seed(seed)
        self.crop_gen = torch.Generator().manual_seed(seed + 17)
        self.order: list[int] = []
        self.cursor = 0

    def indices(self) -> list[int]:
        if self.cursor + self.batch > len(self.order):
            self.order = torch.randperm(self.n_items, generator=self.order_gen).tolist()
            self.cursor = 0
        chosen = self.order[self.cursor : self.cursor + self.batch]
        self.cursor += self.batch
        return chosen


def _refuse_cuda() -> None:
    if torch.cuda.is_available():
        raise SystemExit("cuda is visible; refusing to start rather than risk GPU spend")


def _require_fresh(path: Path) -> None:
    if path.exists():
        raise FileExistsError(path)


def _refuse_stem(stem: str) -> None:
    if stem in FORBIDDEN_STEMS or "shortcut" in stem or "glu" in stem:
        raise SystemExit(f"refusing to overwrite a preserved run ({stem})")


def _save_encoders(stem: str, model: SlotLoopEar) -> tuple[str, str]:
    encoder_path = Path("results") / f"{stem}_encoder.safetensors"
    teacher_path = Path("results") / f"{stem}_teacher.safetensors"
    _require_fresh(encoder_path)
    _require_fresh(teacher_path)
    encoder_path.parent.mkdir(parents=True, exist_ok=True)
    save_file(model.encoder.state_dict(), str(encoder_path))
    save_file(model.teacher_encoder.state_dict(), str(teacher_path))
    return str(encoder_path), str(teacher_path)


def _save_checkpoint(
    path: Path,
    model: SlotLoopEar,
    optimizer: torch.optim.Optimizer,
    step: int,
    total_steps: int,
    name: str,
    config: dict[str, Any],
) -> None:
    _require_fresh(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "step": int(step),
            "total_steps": int(total_steps),
            "name": name,
            "student_encoder": model.encoder.state_dict(),
            "teacher_encoder": model.teacher_encoder.state_dict(),
            "horizons": model.predictor.heads.state_dict(),
            "horizon_steps": list(model.predictor.horizons),
            "order_head": model.order_head.state_dict(),
            "optimizer": optimizer.state_dict(),
            "rng": capture_rng(),
            "config": config,
        },
        path,
    )


def _float_row(stats: dict[str, torch.Tensor], step: int, lr: float, ema: float, grad_norm: float) -> dict[str, float | int]:
    row: dict[str, float | int] = {
        "step": int(step),
        "lr": float(lr),
        "ema": float(ema),
        "grad_norm": float(grad_norm),
    }
    for key, value in stats.items():
        row[key] = float(value.detach())
    return row


def _load_waves(cache: MelCache, indices: list[int], starts: torch.Tensor, audio_root: Path) -> torch.Tensor:
    waves = []
    for index, start in zip(indices, starts.tolist()):
        path = audio_path(audio_root, cache.rows[int(index)])
        waves.append(read_crop_waveform(path, int(start)))
    return torch.stack(waves, dim=0)


def _mel_from_waves(
    waves: torch.Tensor,
    frame_valid: torch.Tensor,
    mel_bank: torch.nn.Module,
    mean: torch.Tensor,
    std: torch.Tensor,
) -> torch.Tensor:
    spec = waveform_logmel(waves, mel_bank)
    if spec.ndim == 2:
        spec = spec.unsqueeze(0)
    if spec.ndim != 3 or int(spec.shape[1]) != N_FRAMES or int(spec.shape[0]) != int(frame_valid.shape[0]):
        raise RuntimeError(f"mixture log-mel shape {tuple(spec.shape)}")
    return normalize_logmel(spec, mean, std) * frame_valid.to(spec.dtype).unsqueeze(-1)


def _alignment_error(cache: MelCache, audio_root: Path, mel_bank: torch.nn.Module) -> float:
    gen = torch.Generator().manual_seed(0)
    chosen = list(range(min(4, len(cache))))
    crops = cache.crop_once(chosen, gen)
    worst = 0.0
    for row, index in enumerate(chosen):
        wave = read_crop_waveform(audio_path(audio_root, cache.rows[index]), int(crops["start"][row]))
        recon = normalize_logmel(waveform_logmel(wave, mel_bank), cache.mean, cache.std)
        mask = crops["frame_valid"][row].unsqueeze(-1)
        err = float(((recon - crops["mel"][row]).abs() * mask).max())
        worst = max(worst, err)
    return worst


def _prefetch_starss() -> None:
    from loopear.d.causal_probe import _event_module

    module = _event_module()
    manifest = module.load_manifest(Path("data/manifests/starss23.json"))
    rows = list(manifest["items"])
    onsets, pairs = module._collect(rows)
    needed = {item["id"] for item in onsets} | {item["id"] for item in pairs}
    cached = 0
    for row in rows:
        if row["id"] not in needed:
            continue
        module._wave(row)
        cached += 1
        if cached % 10 == 0:
            print(json.dumps({"starss_cached": cached, "needed": len(needed)}), flush=True)
    print(json.dumps({"starss_cached": cached, "needed": len(needed)}), flush=True)


def _wait_prefetch() -> None:
    global _PREFETCH
    if _PREFETCH is None:
        return
    code = int(_PREFETCH.wait())
    _PREFETCH = None
    print(json.dumps({"starss_prefetch_returncode": code}), flush=True)


def _counts(model: SlotLoopEar) -> dict[str, int]:
    return {
        "encoder": sum(p.numel() for p in model.encoder.parameters()),
        "horizons": sum(p.numel() for p in model.predictor.parameters()),
        "order_head": sum(p.numel() for p in model.order_head.parameters()),
        "student": sum(p.numel() for p in model.student_parameters()),
        "teacher": sum(p.numel() for p in model.teacher_encoder.parameters()),
    }


def _fixed_probe(cache: MelCache, batch: int, n_batches: int, seed: int) -> list[dict[str, torch.Tensor]]:
    order_gen = torch.Generator().manual_seed(int(seed))
    crop_gen = torch.Generator().manual_seed(int(seed) + 17)
    order: list[int] = []
    cursor = 0
    stored: list[dict[str, torch.Tensor]] = []
    for _ in range(int(n_batches)):
        if cursor + int(batch) > len(order):
            order = torch.randperm(len(cache), generator=order_gen).tolist()
            cursor = 0
        chosen = order[cursor : cursor + int(batch)]
        cursor += int(batch)
        crops = cache.crop_once(chosen, crop_gen)
        mel = crops["mel"]
        stored.append({"real": mel, "zeros": torch.zeros_like(mel), "valid": crops["frame_valid"]})
    return stored


def _score_probe(model: SlotLoopEar, stored: list[dict[str, torch.Tensor]], batch: int) -> dict[str, float]:
    training = model.training
    model.eval()
    real_sum = 0.0
    perm_sum = 0.0
    silent_sum = 0.0
    with torch.no_grad():
        for item in stored:
            mel = item["real"]
            valid = item["valid"]
            scrambled = make_order_negative(mel, PATCH_FRAMES, valid)
            if not isinstance(scrambled, tuple):
                raise RuntimeError("order negative did not return the validity mask")
            mel_perm, valid_perm = scrambled
            real_sum += float(slot_predictive_nce(model, mel, valid))
            perm_sum += float(slot_predictive_nce(model, mel_perm, valid_perm))
            silent_sum += float(slot_predictive_nce(model, item["zeros"], valid))
    if training:
        model.train()
    n = float(len(stored))
    real = real_sum / n
    perm = perm_sum / n
    silent = silent_sum / n
    chance = chance_nce_combined(int(batch))
    return {
        "real_loss": real,
        "perm_loss": perm,
        "gap_nats": perm - real,
        "silent_loss": silent,
        "chance": chance,
        "silent_minus_chance": silent - chance,
        "silent_near_chance_4_290": abs(silent - CHANCE_NCE) <= 0.1,
    }


def _control_report(
    stem: str,
    finished: int,
    model: SlotLoopEar,
    cache: MelCache,
    probe_batches: list[dict[str, torch.Tensor]],
    batch: int,
    seed: int,
    teacher_path: str,
    encoder_path: str,
    mel_bank: torch.nn.Module,
    esc50_examples: list[dict[str, Any]],
    probe_handle,
) -> dict[str, Any]:
    rng_state = torch.get_rng_state()
    training = model.training
    try:
        torch.manual_seed(int(seed) + 91000 + int(finished))
        scored = _score_probe(model, probe_batches, batch)
        temporal = slot_teacher_stats(model.teacher_encoder, cache, 8, batch, seed)
        scored["step"] = int(finished)
        probe_handle.write(json.dumps(scored, sort_keys=True) + "\n")
        probe_handle.flush()
        protocol_path = Path("results") / f"{stem}_step{finished}_protocol.json"
        _require_fresh(protocol_path)
        _wait_prefetch()
        proc = subprocess.run(
            [
                sys.executable,
                str(ROOT / "scripts" / "eval_loopear_causal.py"),
                "--slot-encoder",
                encoder_path,
                "--control-report",
                str(protocol_path),
            ],
            cwd=str(ROOT),
            capture_output=True,
            text=True,
        )
        if protocol_path.exists():
            protocol = json.loads(protocol_path.read_text(encoding="utf-8"))
            protocol["subprocess_returncode"] = int(proc.returncode)
        else:
            protocol = {
                "error": "protocol subprocess failed",
                "returncode": int(proc.returncode),
                "stderr": proc.stderr[-4000:],
                "stdout": proc.stdout[-1000:],
            }
        if int(proc.returncode) != 0:
            raise RuntimeError(f"slot protocol failed at step {finished}: {proc.stderr[-2000:]}")
        model.eval()
        ood = score_esc50_ood(model.encoder, esc50_examples, cache.mean, cache.std, mel_bank, seed=int(seed))
        esc50 = {key: value for key, value in ood.items() if key != "clips"}
    finally:
        torch.set_rng_state(rng_state)
        if training:
            model.train()
    payload = {
        "step": int(finished),
        "encoder_weights": encoder_path,
        "teacher_weights": teacher_path,
        "silent_loss": scored["silent_loss"],
        "scramble_gap": scored["gap_nats"],
        "real_nce": scored["real_loss"],
        "perm_nce": scored["perm_loss"],
        "chance": scored["chance"],
        "silent_minus_chance": scored["silent_minus_chance"],
        "silent_near_chance_4_290": scored["silent_near_chance_4_290"],
        "teacher_offdiag_cosine": temporal["teacher_offdiag_temporal_cosine"],
        "teacher_rank": temporal["mean_within_crop_effective_rank"],
        "teacher_min_rank": temporal["min_within_crop_effective_rank"],
        "mean_slot_cosine": temporal["mean_slot_cosine"],
        "temporal": temporal,
        "probe": scored,
        "tag_ap": protocol.get("tag_ap"),
        "four_example_ap": protocol.get("four_example_ap"),
        "starss_frame_ap": protocol.get("starss_frame_ap"),
        "onset_lift": protocol.get("onset_lift"),
        "onset_above_background": protocol.get("onset_above_background"),
        "n_onsets": protocol.get("n_onsets"),
        "esc50": esc50,
        "protocol": protocol,
        "fsd50k_test_audio_read": False,
        "sealed_realdesed_test_read": False,
        "dipco_scored": False,
        "reference_pr5_frame_ap": PR5_FRAME_AP,
        "reference_pr5_onset_lift": PR5_ONSET_LIFT,
        "reference_pr6_tag_ap": PR6_TAG_AP,
    }
    dest = Path("results") / f"{stem}_step{finished}_control.json"
    _require_fresh(dest)
    write_result_json(dest, payload)
    print(json.dumps({
        "control": int(finished),
        "silent_loss": payload["silent_loss"],
        "scramble_gap": payload["scramble_gap"],
        "teacher_offdiag_cosine": payload["teacher_offdiag_cosine"],
        "teacher_rank": payload["teacher_rank"],
        "mean_slot_cosine": payload["mean_slot_cosine"],
        "tag_ap": payload["tag_ap"],
        "four_example_ap": payload["four_example_ap"],
        "starss_frame_ap": payload["starss_frame_ap"],
        "onset_lift": payload["onset_lift"],
        "esc50": f"{esc50['n_correct']}/{esc50['n_clips']}",
        "silent_near_chance_4_290": payload["silent_near_chance_4_290"],
    }), flush=True)
    return payload


def run_experiment(
    stem: str,
    cache: MelCache,
    audio_root: Path,
    mel_bank: torch.nn.Module,
    steps: int,
    batch: int,
    seed: int,
    config: dict[str, Any],
    esc50_examples: list[dict[str, Any]],
) -> dict[str, Any]:
    set_seed(seed)
    model = SlotLoopEar()
    counts = _counts(model)
    if counts["encoder"] != SLOT_ENCODER_PARAMS:
        raise AssertionError(f"encoder params {counts['encoder']} != {SLOT_ENCODER_PARAMS}")
    if not (680_000 <= counts["encoder"] <= 750_000):
        raise AssertionError(f"encoder params {counts['encoder']} are outside 680k to 750k")
    opt = torch.optim.AdamW(model.student_parameters(), lr=LR, weight_decay=WEIGHT_DECAY, betas=(0.9, 0.999))
    order = Order(len(cache), batch, seed)
    mix_gen = torch.Generator().manual_seed(seed + 404)
    probe_batches = _fixed_probe(cache, batch, 8, seed)
    log_path = Path("results") / f"{stem}.jsonl"
    probe_path = Path("results") / f"{stem}_probes.jsonl"
    ckpt_path = Path("checkpoints") / f"{stem}.pt"
    _require_fresh(log_path)
    _require_fresh(probe_path)
    _require_fresh(ckpt_path)
    log_path.parent.mkdir(parents=True, exist_ok=True)
    train_wall = 0.0
    train_cpu = 0.0
    gate_wall = 0.0
    gate_cpu = 0.0
    rows: list[dict[str, Any]] = []
    controls: list[dict[str, Any]] = []
    with log_path.open("w", encoding="utf-8") as handle, probe_path.open("w", encoding="utf-8") as probe_handle:
        for step in range(int(steps)):
            cpu0 = cpu_seconds()
            wall0 = time.perf_counter()
            chosen = order.indices()
            crops = cache.crop_once(chosen, order.crop_gen)
            mel = crops["mel"]
            frame_valid = crops["frame_valid"]
            waves = _load_waves(cache, chosen, crops["start"], audio_root)
            mix_rows, mix_partners = mix_selection(batch, mix_gen)
            mix_mel = None
            mix_valid = None
            if int(mix_rows.numel()) > 0:
                mixed, _scale, _snr = mix_selected_waveforms(waves, mix_rows, mix_partners, mix_gen)
                mix_valid = frame_valid[mix_rows] | frame_valid[mix_partners]
                mix_mel = _mel_from_waves(mixed, mix_valid, mel_bank, cache.mean, cache.std)
            model.train()
            lr = lr_at(step, steps)
            set_lr(opt, lr)
            out = slot_step_loss(
                model,
                mel,
                frame_valid,
                step=step,
                mix_mel=mix_mel,
                mix_frame_valid=mix_valid,
                mix_rows=mix_rows if mix_mel is not None else None,
                mix_partners=mix_partners if mix_mel is not None else None,
            )
            for key in FINITE_KEYS:
                if not torch.isfinite(out[key]):
                    bad = {name: float(out[name].detach()) for name in FINITE_KEYS}
                    raise RuntimeError(f"non-finite {key} at step {step}: {json.dumps(bad)}")
            opt.zero_grad(set_to_none=True)
            out["loss"].backward()
            grad_norm = torch.nn.utils.clip_grad_norm_(model.student_parameters(), GRAD_CLIP)
            opt.step()
            momentum = ema_at(step, steps)
            model.ema_update(momentum)
            record = _float_row(out, step, lr, momentum, float(grad_norm))
            rows.append(record)
            handle.write(json.dumps(record, sort_keys=True) + "\n")
            handle.flush()
            train_wall += time.perf_counter() - wall0
            train_cpu += cpu_seconds() - cpu0
            finished = step + 1
            if finished % 50 == 0 or finished == int(steps):
                print(
                    f"LoopEar-Slot step {step} loss {record['loss']:.4f} "
                    f"loss_nce {record['loss_nce']:.4f} loss_order {record['loss_order']:.4f} "
                    f"loss_slot_mix {record['loss_slot_mix']:.4f} loss_div {record['loss_div']:.4f} "
                    f"mean_slot_cosine {record['mean_slot_cosine']:.4f}",
                    flush=True,
                )
            if finished == 50:
                step50_path = Path("results") / f"{stem}_step50.json"
                _require_fresh(step50_path)
                write_result_json(step50_path, {"finished": 50, "record": record})
                print(json.dumps({"step50": record}), flush=True)
            if finished in CHECKPOINT_STEPS:
                saved_encoder, saved_teacher = _save_encoders(f"{stem}_step{finished}", model)
                _save_checkpoint(
                    Path("checkpoints") / f"{stem}_step{finished}.pt",
                    model,
                    opt,
                    finished,
                    steps,
                    "LoopEar-Slot",
                    config,
                )
                print(json.dumps({"checkpoint": finished, "stem": stem}), flush=True)
                control_wall0 = time.perf_counter()
                control_cpu0 = cpu_seconds()
                control = _control_report(
                    stem,
                    finished,
                    model,
                    cache,
                    probe_batches,
                    batch,
                    seed,
                    saved_teacher,
                    saved_encoder,
                    mel_bank,
                    esc50_examples,
                    probe_handle,
                )
                control["wall_s"] = time.perf_counter() - control_wall0
                control["cpu_s"] = cpu_seconds() - control_cpu0
                controls.append(control)
                gate_wall += float(control["wall_s"])
                gate_cpu += float(control["cpu_s"])
    encoder_path, teacher_path = _save_encoders(stem, model)
    _save_checkpoint(ckpt_path, model, opt, len(rows), steps, "LoopEar-Slot", config)
    final = controls[-1] if controls else {}
    summary = {
        "name": "LoopEar-Slot",
        "steps": len(rows),
        "steps_requested": int(steps),
        "batch": int(batch),
        "seed": int(seed),
        "params": counts,
        "loss_first": rows[0]["loss"] if rows else None,
        "loss_last": rows[-1]["loss"] if rows else None,
        "loss_min": min(float(row["loss"]) for row in rows) if rows else None,
        "wall_s": train_wall,
        "cpu_s": train_cpu,
        "gate_wall_s": gate_wall,
        "gate_cpu_s": gate_cpu,
        "sec_per_step": None if not rows else train_wall / float(len(rows)),
        "controls": controls,
        "probe_log": str(probe_path),
        "encoder_weights": encoder_path,
        "teacher_weights": teacher_path,
        "checkpoint": str(ckpt_path),
        "log": str(log_path),
        "peak_rss_gb": peak_rss_gb(),
        "gpu_usd": 0.0,
        "reference_pr5_frame_ap": PR5_FRAME_AP,
        "reference_pr5_onset_lift": PR5_ONSET_LIFT,
        "reference_pr6_tag_ap": PR6_TAG_AP,
        "final_tag_ap": final.get("tag_ap"),
        "final_frame_ap": final.get("starss_frame_ap"),
        "final_onset_lift": final.get("onset_lift"),
        "final_silent_loss": final.get("silent_loss"),
        "final_mean_slot_cosine": final.get("mean_slot_cosine"),
    }
    if final.get("starss_frame_ap") is not None:
        summary["beats_pr5_frame_ap"] = float(final["starss_frame_ap"]) > PR5_FRAME_AP
        summary["beats_pr5_onset_lift"] = float(final["onset_lift"]) > PR5_ONSET_LIFT
        summary["matches_or_beats_pr6_tag_ap"] = float(final["tag_ap"]) >= PR6_TAG_AP
    summary_path = Path("results") / f"{stem}.json"
    _require_fresh(summary_path)
    write_result_json(summary_path, summary)
    del model, opt
    gc.collect()
    return summary


def _prepare(manifest_path: Path, cache_dir: Path, frontend_path: Path) -> tuple[MelCache, dict[str, Any]]:
    manifest = load_manifest(manifest_path)
    rows = items_for(manifest, "h20")
    assert_train_rows(rows)
    digest = sha256_of_ids(rows)
    stored = manifest["subset_id_sha256"]["h20"]
    if digest != stored or digest != H20_ID_SHA:
        raise SystemExit(f"h20 id hash {digest} stored {stored}")
    if len(rows) != 7405:
        raise SystemExit(f"h20 clip count {len(rows)}")
    payload = load_frontend_config(frontend_path)
    if payload["config_sha256"] != FRONTEND_SHA:
        raise SystemExit(f"frontend hash {payload['config_sha256']}")
    missing = [
        int(row["freesound_id"])
        for row in rows
        if not (cache_dir / f"{int(row['freesound_id'])}.npy").exists()
    ]
    if missing:
        raise SystemExit(f"{len(missing)} h20 log-mels are missing from {cache_dir}")
    for row in rows:
        if row["split"] == "test" or "test" in str(row.get("shard", "")):
            raise PermissionError("training tried to open FSD50K test")
    mean = torch.tensor(payload["mean"], dtype=torch.float32)
    std = torch.tensor(payload["std"], dtype=torch.float32)
    cache = MelCache(rows, cache_dir, mean, std)
    info = {
        "clips": len(rows),
        "hours": sum(float(row["duration_s"]) for row in rows) / 3600.0,
        "subset_id_sha256": digest,
        "frontend_sha256": payload["config_sha256"],
    }
    return cache, info


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest", default="data/manifests/fsd50k_loopear_d.json")
    parser.add_argument("--cache-dir", default="cache/loopear_d_mel")
    parser.add_argument("--frontend", default="data/manifests/loopear_d_frontend.json")
    parser.add_argument("--audio-root", default="data/raw/fsd50k")
    parser.add_argument("--esc50-cache", default="data/esc50_cache")
    parser.add_argument("--steps", type=int, default=20000)
    parser.add_argument("--batch", type=int, default=64)
    parser.add_argument("--seed", type=int, default=SEED)
    parser.add_argument("--stem", default=STEM)
    parser.add_argument("--prefetch-starss", action="store_true")
    args = parser.parse_args()
    _refuse_cuda()
    if args.prefetch_starss:
        torch.set_num_threads(1)
        _prefetch_starss()
        return
    if int(args.batch) != 64 or int(args.seed) != 42 or int(args.steps) != 20000:
        raise SystemExit("LoopEar-Slot is the 20,000-step seed-42 batch-64 run")
    _refuse_stem(str(args.stem))
    torch.set_num_threads(4)
    os.chdir(ROOT)
    init_nce = zero_mel_slot_nce(int(args.batch), int(args.seed))
    init_chance = chance_nce_combined(int(args.batch))
    print(json.dumps({"init_zero_mel_nce": init_nce, "chance_nce": init_chance}), flush=True)
    if init_nce < 3.5 or abs(init_nce - init_chance) > 0.15:
        raise SystemExit(f"init control failed: zero-mel nce {init_nce:.4f} vs chance {init_chance:.4f}")
    ledger = SpendLedger(Path("ledger/loopear_slot_spend.jsonl"), cap_usd=0.0)
    ledger.record("loopear_slot", "cpu", 0.0, "no paid GPU")
    wall0 = time.perf_counter()
    cpu0 = cpu_seconds()
    cache, corpus = _prepare(Path(args.manifest), Path(args.cache_dir), Path(args.frontend))
    audio_root = Path(args.audio_root)
    mel_bank = build_mel()
    align = _alignment_error(cache, audio_root, mel_bank)
    print(json.dumps({"waveform_mel_max_abs": align, "corpus": corpus}), flush=True)
    if align > 0.05:
        raise SystemExit(f"waveform crop does not match the cached mel ({align})")
    global _PREFETCH
    _PREFETCH = subprocess.Popen(
        [sys.executable, str(Path(__file__).resolve()), "--prefetch-starss"],
        cwd=str(ROOT),
    )
    print("loading ashraq/esc50 train", flush=True)
    esc50_examples = load_esc50_train(Path(args.esc50_cache))
    print(json.dumps({"esc50_train_rows": len(esc50_examples)}), flush=True)
    config = {
        "seed": int(args.seed),
        "steps": int(args.steps),
        "batch": int(args.batch),
        "corpus": corpus,
        "horizons": [4, 10, 20],
        "temperature": 0.1,
        "variance_in_total": False,
        "order_weight": 0.5,
        "slot_mix_max": 0.15,
        "slot_mix_ramp": 2000,
        "diversity_weight": 0.05,
        "diversity_cosine_max": 0.2,
        "num_slots": 4,
        "num_iters": 2,
        "stem_layers": 5,
        "gpu_usd": 0.0,
        "from_scratch": True,
        "init_zero_mel_nce": init_nce,
        "init_chance_nce": init_chance,
        "time_position": False,
    }
    summary = run_experiment(
        str(args.stem),
        cache,
        audio_root,
        mel_bank,
        int(args.steps),
        int(args.batch),
        int(args.seed),
        config,
        esc50_examples,
    )
    report = {
        "task": "loopear_slot",
        "gpu_usd": 0.0,
        "cpu_s": cpu_seconds() - cpu0,
        "cpu_hours": hours(cpu_seconds() - cpu0),
        "wall_s": time.perf_counter() - wall0,
        "corpus": corpus,
        "encoder_params": SLOT_ENCODER_PARAMS,
        "init_zero_mel_nce": init_nce,
        "init_chance_nce": init_chance,
        "run": summary,
        "fsd50k_test_audio_read": False,
        "sealed_realdesed_test_read": False,
        "peak_rss_gb": peak_rss_gb(),
    }
    dest = Path("results") / f"{args.stem}_report.json"
    _require_fresh(dest)
    write_result_json(dest, report)
    print(json.dumps({"wrote": str(dest), "gpu_usd": 0.0}), flush=True)


if __name__ == "__main__":
    main()
