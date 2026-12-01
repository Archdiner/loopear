import json
import math
import os
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import torch
from torch import nn

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from loopear.d.four_second import apply_four_second_grid
from loopear.d.hybrid import HybridSlotEncoder
from loopear.d.slot import SlotEncoder, SlotLoopEar, slot_step_loss
from loopear.d import spec as spec_mod
from loopear.d.spec import GRAD_CLIP, SEED, WEIGHT_DECAY, ema_at, lr_at
from loopear.losses import set_seed
from scripts.train_akash_20000 import (
    _BOX,
    _frontend,
    capture_checkpoint,
    latest_full_step,
    restore_checkpoint,
    weights_are_finite,
)
from loopear.d.loop import set_lr


STEPS = 20000
BATCH = 256
MEMORY_FRACTION = 0.45
RUNS = (
    ("run4_hybrid_slots", HybridSlotEncoder),
    ("run5_attn_slots", SlotEncoder),
)


def logging_step(finished: int, finite: bool) -> bool:
    return finished == 1 or finished == 50 or finished % 10 == 0 or not finite


def step_keeps_update(loss_finite: bool, grad_finite: bool) -> bool:
    return bool(loss_finite) and bool(grad_finite)


def _finite_flag(value: torch.Tensor | float) -> bool:
    if torch.is_tensor(value):
        return bool(torch.isfinite(value).all())
    return math.isfinite(float(value))


def _python_number(value: torch.Tensor | float) -> float:
    if torch.is_tensor(value):
        return float(value.detach())
    return float(value)


def _write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def _compile_path(name: str) -> Path:
    return ROOT / "results" / f"{name}_compile.json"


def _read_compile(name: str) -> str:
    path = _compile_path(name)
    if not path.exists():
        return ""
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError:
        return ""
    mode = payload.get("mode")
    return str(mode) if mode in ("eager", "reduce-overhead") else ""


def _remember_compile(name: str, mode: str, detail: str = "") -> None:
    _write_json(
        _compile_path(name),
        {"detail": detail[:300], "mode": mode, "name": name, "utc": datetime.now(timezone.utc).isoformat()},
    )


def _say_compile(name: str, mode: str, detail: str = "") -> None:
    print(json.dumps({"compile": mode, "detail": detail[:300], "name": name}, sort_keys=True), flush=True)


def _use_eager(model: SlotLoopEar, name: str, detail: str) -> None:
    raw = getattr(model.encoder, "_orig_mod", None)
    if raw is not None:
        model.encoder = raw
    _remember_compile(name, "eager", detail)
    _say_compile(name, "eager", detail)


def _maybe_compile(model: SlotLoopEar, name: str) -> str:
    saved = _read_compile(name)
    if saved == "eager" or os.environ.get("LOOPEAR_COMPILE") == "0":
        detail = "an earlier step rejected reduce-overhead" if saved == "eager" else "compile disabled"
        _say_compile(name, "eager", detail)
        return "eager"
    try:
        model.encoder = torch.compile(model.encoder, mode="reduce-overhead")
    except Exception as exc:
        detail = f"{type(exc).__name__}: {exc}"
        _use_eager(model, name, detail)
        return "eager"
    _say_compile(name, "reduce-overhead")
    return "reduce-overhead"


def _heartbeat(name: str, finished: int, finite: bool, loss: float | None) -> None:
    payload = {
        "dseq": os.environ.get("LOOPEAR_DSEQ", ""),
        "finite": bool(finite),
        "loss": loss,
        "name": name,
        "step": int(finished),
        "utc": datetime.now(timezone.utc).isoformat(),
    }
    _write_json(ROOT / "results" / f"{name}_heartbeat.json", payload)


def _forward(model: SlotLoopEar, mel, frame_valid, step: int, mix_mel, mix_valid, mix_rows, mix_partners):
    with torch.amp.autocast("cuda", dtype=torch.bfloat16):
        return slot_step_loss(
            model,
            mel,
            frame_valid,
            step=step,
            mix_mel=mix_mel,
            mix_frame_valid=mix_valid,
            mix_rows=mix_rows if mix_mel is not None else None,
            mix_partners=mix_partners if mix_mel is not None else None,
        )


def _apply_step(model, opt, scaler, loss, momentum: float) -> tuple[bool, torch.Tensor | float]:
    loss_finite = _finite_flag(loss)
    if not loss_finite:
        del loss
        opt.zero_grad(set_to_none=True)
        return False, 0.0
    opt.zero_grad(set_to_none=True)
    scaler.scale(loss).backward()
    scaler.unscale_(opt)
    grad_norm = torch.nn.utils.clip_grad_norm_(model.student_parameters(), GRAD_CLIP)
    if step_keeps_update(True, _finite_flag(grad_norm)):
        scaler.step(opt)
        scaler.update()
        model.ema_update(momentum)
        return True, grad_norm
    opt.zero_grad(set_to_none=True)
    scaler.update()
    return False, grad_norm


def _build(name: str, factory) -> SlotLoopEar:
    model = SlotLoopEar(encoder_builder=factory)
    count = sum(parameter.numel() for parameter in model.encoder.parameters())
    if not 680_000 <= count <= 750_000:
        raise SystemExit(f"{name} encoder has {count} parameters")
    return model


def _prepare_runtime() -> None:
    os.environ.setdefault("HF_HUB_CACHE", str(ROOT / "hf-cache"))
    os.environ["LOOPEAR_WORKERS"] = "0"
    os.environ["LOOPEAR_LOAD_THREADS"] = "4"
    torch.set_num_threads(1)
    torch.backends.cudnn.benchmark = True
    grid = apply_four_second_grid()
    if spec_mod.N_FRAMES != 400 or spec_mod.GRID_T != 100 or spec_mod.CROP_SAMPLES != 64000:
        raise SystemExit(f"4.0 s grid did not apply: {grid}")
    spec_mod.LR = float(os.environ.get("LOOPEAR_LR", "0.0006"))


def _rows():
    rows = _BOX.load_rows()
    absent = [int(row["freesound_id"]) for row in rows if not _BOX.audio_path(_BOX.AUDIO_ROOT, row).exists()]
    if absent:
        _BOX.extract_h20(rows)
    return rows


def _batch(model, opt, scaler, mix_gen, mel_bank, mean, std, waves, frame_valid, step: int, name: str, compile_mode: str):
    device = waves.device
    frame_valid = frame_valid.to(device)
    mel = _BOX.mels_from_waves(waves, frame_valid, mel_bank, mean, std)
    mix_rows, mix_partners = _BOX.mix_selection(int(waves.shape[0]), mix_gen)
    mix_mel = None
    mix_valid = None
    if int(mix_rows.numel()) > 0:
        mixed, _scale, _snr = _BOX.mix_selected_waveforms(waves, mix_rows, mix_partners, mix_gen)
        mix_valid = frame_valid[mix_rows] | frame_valid[mix_partners]
        mix_mel = _BOX.mels_from_waves(mixed, mix_valid, mel_bank, mean, std)
    model.train()
    momentum = ema_at(step, STEPS)
    set_lr(opt, lr_at(step, STEPS))
    out = None
    try:
        out = _forward(model, mel, frame_valid, step, mix_mel, mix_valid, mix_rows, mix_partners)
        applied, grad_norm = _apply_step(model, opt, scaler, out["loss"], momentum)
    except Exception as exc:
        if compile_mode != "reduce-overhead":
            raise
        detail = f"{type(exc).__name__}: {exc}"
        out = None
        _use_eager(model, name, detail)
        print(json.dumps({"compile_restart": name, "mode": "eager"}, sort_keys=True), flush=True)
        raise SystemExit(3)
    if out is None:
        raise RuntimeError(f"{name} produced no loss")
    finite = bool(applied)
    finished = step + 1
    loss_value = None
    grad_value = None
    if logging_step(finished, finite):
        loss_value = _python_number(out["loss"])
        grad_value = _python_number(grad_norm)
    del out
    return {
        "applied": applied,
        "compile_mode": compile_mode,
        "finite": finite,
        "finished": finished,
        "grad_norm": grad_value,
        "loss": loss_value,
        "momentum": momentum,
    }


def _child(name: str, factory, smoke: bool) -> None:
    torch.cuda.set_per_process_memory_fraction(MEMORY_FRACTION, 0)
    _prepare_runtime()
    if not torch.cuda.is_available():
        raise SystemExit("the showdown needs the 4090")
    set_seed(SEED)
    device = torch.device("cuda")
    rows = _rows()
    mel_bank, mean, std = _frontend()
    resume = 0 if smoke else latest_full_step(name)
    if resume >= STEPS:
        print(json.dumps({"skip": name, "step": resume}), flush=True)
        return
    model = _build(name, factory).to(device)
    opt = torch.optim.AdamW(model.student_parameters(), lr=float(spec_mod.LR), weight_decay=WEIGHT_DECAY, betas=(0.9, 0.999))
    scaler = torch.amp.GradScaler("cuda", enabled=False)
    mix_gen = torch.Generator().manual_seed(SEED + 404)
    steps = 1 if smoke else STEPS
    loader = _BOX.make_loader(rows, BATCH, steps, SEED, 0, resume)
    if resume:
        blob = torch.load(ROOT / "checkpoints" / f"{name}_step{resume}.pt", map_location="cpu", weights_only=False)
        restore_checkpoint(model, opt, scaler, mix_gen, loader.dataset, blob, name, resume)
        model.to(device)
    compile_mode = _maybe_compile(model, name)
    log_path = ROOT / "results" / f"{name}.jsonl"
    log_path.parent.mkdir(parents=True, exist_ok=True)
    if resume:
        _BOX.trim_log(log_path, resume)
    mode = "a" if resume else "w"
    with log_path.open(mode, encoding="utf-8") as handle:
        for offset, (waves, frame_valid) in enumerate(loader):
            step = resume + offset
            waves = waves.to(device, non_blocking=False)
            result = _batch(model, opt, scaler, mix_gen, mel_bank, mean, std, waves, frame_valid, step, name, compile_mode)
            compile_mode = result["compile_mode"]
            finished = int(result["finished"])
            finite = bool(result["finite"])
            if logging_step(finished, finite):
                row = {
                    "batch": BATCH,
                    "finite": int(finite),
                    "grad_norm": result["grad_norm"],
                    "loss": result["loss"],
                    "lr": float(lr_at(step, STEPS)),
                    "step": int(step),
                    "workers": 0,
                }
                handle.write(json.dumps(row, sort_keys=True) + "\n")
                handle.flush()
                print(
                    f"{name} step {finished} loss {result['loss']} finite {finite} batch {BATCH} compile {compile_mode}",
                    flush=True,
                )
            _heartbeat(name, finished, finite, result["loss"] if logging_step(finished, finite) else None)
            if smoke:
                _write_json(
                    ROOT / "results" / f"{name}_smoke.json",
                    {
                        "compile": compile_mode,
                        "finite": finite,
                        "loss": result["loss"],
                        "name": name,
                        "step": 1,
                    },
                )
                if not finite:
                    raise SystemExit(f"{name} smoke step is non-finite")
                return
            if finished == 50:
                _write_json(
                    ROOT / "results" / f"{name}_step50.json",
                    {"batch": BATCH, "finite": finite, "loss": result["loss"], "name": name, "step": 50},
                )
            save_final = finished == STEPS and weights_are_finite(model)
            save_periodic = finite and finished % 100 == 0 and finished != STEPS
            if save_final or save_periodic:
                payload = capture_checkpoint(model, opt, scaler, mix_gen, loader.dataset, finished, name, BATCH)
                _BOX.save_torch(ROOT / "checkpoints" / f"{name}_step{finished}.pt", payload)
                print(json.dumps({"checkpoint": finished, "full_state": True, "name": name}), flush=True)
    _write_json(
        ROOT / "results" / f"{name}_done.json",
        {"finished_at": datetime.now(timezone.utc).isoformat(), "name": name, "steps": STEPS},
    )


def _spawn(name: str, smoke: bool) -> subprocess.Popen:
    env = os.environ.copy()
    env["LOOPEAR_SHOWDOWN_CHILD"] = name
    env["LOOPEAR_SHOWDOWN_SMOKE"] = "1" if smoke else "0"
    env["PYTHONPATH"] = str(ROOT)
    log_path = ROOT / "results" / f"{name}.log"
    log_path.parent.mkdir(parents=True, exist_ok=True)
    handle = log_path.open("ab", buffering=0)
    return subprocess.Popen(
        [sys.executable, "-u", str(Path(__file__).resolve())],
        cwd=str(ROOT),
        env=env,
        stdout=handle,
        stderr=subprocess.STDOUT,
    )


def _parent() -> None:
    _prepare_runtime()
    rows = _rows()
    counts = {}
    for name, factory in RUNS:
        encoder = factory()
        counts[name] = sum(parameter.numel() for parameter in encoder.parameters())
        del encoder
        if not 680_000 <= counts[name] <= 750_000:
            raise SystemExit(f"{name} encoder has {counts[name]} parameters")
    _write_json(
        ROOT / "results" / "plan.json",
        {
            "background_slot": False,
            "batch": BATCH,
            "encoder_params": counts,
            "load_threads": 4,
            "lr": float(spec_mod.LR),
            "memory_fraction": MEMORY_FRACTION,
            "parallel": True,
            "rows": len(rows),
            "runs": [name for name, _factory in RUNS],
            "seed": SEED,
            "sharing": "none",
            "steps": STEPS,
            "warm_start": False,
            "workers": 0,
        },
    )
    print(json.dumps({"plan": "showdown", "encoder_params": counts, "sharing": "none"}, sort_keys=True), flush=True)
    smoke_path = ROOT / "results" / "smoke_showdown.json"
    smoke_done = False
    if smoke_path.exists():
        try:
            smoke_done = json.loads(smoke_path.read_text(encoding="utf-8")).get("ok") is True
        except json.JSONDecodeError:
            smoke_done = False
    if not smoke_done:
        procs = [_spawn(name, True) for name, _factory in RUNS]
        codes = [proc.wait() for proc in procs]
        if any(code == 3 for code in codes):
            print(json.dumps({"compile": "restart eager"}, sort_keys=True), flush=True)
            procs = [_spawn(name, True) for name, _factory in RUNS]
            codes = [proc.wait() for proc in procs]
        rows_out = {}
        ok = all(code == 0 for code in codes)
        for name, _factory in RUNS:
            path = ROOT / "results" / f"{name}_smoke.json"
            if not path.exists():
                ok = False
                rows_out[name] = {"finite": False}
                continue
            rows_out[name] = json.loads(path.read_text(encoding="utf-8"))
            if rows_out[name].get("finite") is not True:
                ok = False
        _write_json(smoke_path, {"ok": ok, "runs": rows_out, "utc": datetime.now(timezone.utc).isoformat()})
        if not ok:
            print(json.dumps({"smoke": "failed"}, sort_keys=True), flush=True)
            raise SystemExit(2)
        print(json.dumps({"smoke": "ok"}, sort_keys=True), flush=True)
    procs = []
    for name, _factory in RUNS:
        if latest_full_step(name) >= STEPS or (ROOT / "results" / f"{name}_done.json").exists():
            print(json.dumps({"skip": name, "reason": "finished"}), flush=True)
            continue
        procs.append(_spawn(name, False))
    codes = [proc.wait() for proc in procs]
    if any(code != 0 for code in codes):
        raise SystemExit(1)
    _write_json(
        ROOT / "results" / "train_done.json",
        {"box_eval": False, "finished_at": datetime.now(timezone.utc).isoformat(), "steps": STEPS},
    )


def main() -> None:
    child = os.environ.get("LOOPEAR_SHOWDOWN_CHILD", "")
    if child:
        factories = {name: factory for name, factory in RUNS}
        if child not in factories:
            raise SystemExit(f"unknown showdown run {child}")
        _child(child, factories[child], os.environ.get("LOOPEAR_SHOWDOWN_SMOKE") == "1")
        return
    _parent()


if __name__ == "__main__":
    main()
