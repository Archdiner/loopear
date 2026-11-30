import gc
import importlib.util
import json
import math
import os
import random
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable

import numpy as np
import torch
from torch import nn

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from loopear.d.causal import causal_step_loss, exp1_loss, frequency_pool, visible_from_frames
from loopear.d.four_second import apply_four_second_grid
from loopear.d.frontend import build_mel, load_frontend_config
from loopear.d.fsd import audio_path
from loopear.d.loop import set_lr
from loopear.d.slot import slot_predictive_nce, slot_step_loss
from loopear.d import spec as spec_mod
from loopear.d.spec import GRAD_CLIP, SEED, WEIGHT_DECAY, ema_at, lr_at
from loopear.losses import set_seed


def _overnight():
    path = Path(__file__).with_name("overnight_4090.py")
    spec = importlib.util.spec_from_file_location("overnight_4090_runtime", path)
    if spec is None or spec.loader is None:
        raise ImportError(path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


_BOX = _overnight()


STEPS = 20000
SAVE_EVERY_STEPS = 100
BATCH = 256
HUGE_GRAD_NORM = 1.0e8
RUNS = (
    ("run1_attn", "attention", _BOX.attention_builder, causal_step_loss, False),
    ("run3_convglu", "convglu", _BOX.convglu_builder, slot_step_loss, True),
)
RNG_FIELDS = ("torch", "cuda", "numpy", "python", "mix", "crop", "crop_draw")


def update_allowed(grad_norm: float) -> bool:
    return math.isfinite(grad_norm) and float(grad_norm) <= HUGE_GRAD_NORM


def preclip_grad_norm(parameters) -> float:
    total = None
    for param in parameters:
        grad = param.grad
        if grad is None:
            continue
        value = grad.detach().float().square().sum()
        total = value if total is None else total + value
    if total is None:
        return 0.0
    return float(torch.sqrt(total))


def weights_are_finite(model: nn.Module) -> bool:
    for param in model.parameters():
        if not torch.isfinite(param).all():
            return False
    return True


def checkpoint_is_full(blob: dict[str, Any]) -> bool:
    if not isinstance(blob, dict):
        return False
    encoder = blob.get("encoder")
    teacher = blob.get("teacher")
    predictor = blob.get("predictor")
    order_head = blob.get("order_head")
    optimizer = blob.get("optimizer")
    scaler = blob.get("scaler")
    rng = blob.get("rng")
    if not isinstance(encoder, dict) or not encoder:
        return False
    if not isinstance(teacher, dict) or not teacher:
        return False
    if not isinstance(predictor, dict) or not predictor:
        return False
    if not isinstance(order_head, dict) or not order_head:
        return False
    if not isinstance(optimizer, dict) or "state" not in optimizer or "param_groups" not in optimizer:
        return False
    if not isinstance(scaler, dict) or "state_dict" not in scaler:
        return False
    if not isinstance(blob.get("step"), int) or int(blob["step"]) < 1:
        return False
    if not isinstance(rng, dict) or any(name not in rng for name in RNG_FIELDS):
        return False
    return True


def _cpu_tree(value: Any) -> Any:
    if torch.is_tensor(value):
        return value.detach().to("cpu")
    if isinstance(value, dict):
        return {key: _cpu_tree(item) for key, item in value.items()}
    if isinstance(value, list):
        return [_cpu_tree(item) for item in value]
    if isinstance(value, tuple):
        return tuple(_cpu_tree(item) for item in value)
    return value


def capture_rng(mix_gen: torch.Generator, dataset: Any) -> dict[str, Any]:
    cuda = torch.cuda.get_rng_state_all() if torch.cuda.is_available() else []
    return {
        "torch": torch.get_rng_state(),
        "cuda": cuda,
        "numpy": np.random.get_state(),
        "python": random.getstate(),
        "mix": mix_gen.get_state(),
        "crop": dataset.generator.get_state(),
        "crop_draw": int(dataset._draw),
    }


def capture_checkpoint(
    model: nn.Module,
    opt: torch.optim.Optimizer,
    scaler: torch.amp.GradScaler,
    mix_gen: torch.Generator,
    dataset: Any,
    step: int,
    name: str,
    batch: int,
) -> dict[str, Any]:
    payload = {
        "batch": int(batch),
        "encoder": _BOX.plain_encoder_state(model.encoder),
        "name": name,
        "optimizer": _cpu_tree(opt.state_dict()),
        "order_head": {key: value.detach().cpu() for key, value in model.order_head.state_dict().items()},
        "predictor": {key: value.detach().cpu() for key, value in model.predictor.state_dict().items()},
        "rng": _cpu_tree(capture_rng(mix_gen, dataset)),
        "scaler": {"enabled": False, "state_dict": scaler.state_dict()},
        "step": int(step),
        "teacher": _BOX.plain_encoder_state(model.teacher_encoder),
    }
    if not checkpoint_is_full(payload):
        raise RuntimeError(f"{name} checkpoint is not full state")
    return payload


def restore_rng(rng: dict[str, Any], mix_gen: torch.Generator, dataset: Any) -> None:
    torch.set_rng_state(rng["torch"])
    cuda = rng["cuda"]
    if torch.cuda.is_available() and isinstance(cuda, (list, tuple)) and len(cuda) == torch.cuda.device_count():
        torch.cuda.set_rng_state_all(cuda)
    np.random.set_state(rng["numpy"])
    random.setstate(rng["python"])
    mix_gen.set_state(rng["mix"])
    dataset.generator.set_state(rng["crop"])
    dataset._draw = int(rng["crop_draw"])


def _move_optimizer(opt: torch.optim.Optimizer) -> None:
    for group in opt.param_groups:
        for param in group["params"]:
            state = opt.state.get(param)
            if not state:
                continue
            for key, value in list(state.items()):
                if torch.is_tensor(value):
                    state[key] = value.to(device=param.device)


def restore_checkpoint(
    model: nn.Module,
    opt: torch.optim.Optimizer,
    scaler: torch.amp.GradScaler,
    mix_gen: torch.Generator,
    dataset: Any,
    blob: dict[str, Any],
    name: str,
    step: int,
) -> None:
    if not checkpoint_is_full(blob):
        raise SystemExit(f"{name} step {step} is encoder-only and is not a resume")
    if int(blob["step"]) != int(step) or blob.get("name") != name:
        raise SystemExit(f"resume checkpoint is {blob.get('name')} step {blob.get('step')}")
    model.encoder.load_state_dict(_BOX.loadable_encoder_state(blob["encoder"]))
    model.teacher_encoder.load_state_dict(_BOX.loadable_encoder_state(blob["teacher"]))
    model.predictor.load_state_dict(blob["predictor"])
    model.order_head.load_state_dict(blob["order_head"])
    model.teacher_encoder.eval()
    for param in model.teacher_encoder.parameters():
        param.requires_grad_(False)
    opt.load_state_dict(blob["optimizer"])
    _move_optimizer(opt)
    scaler.load_state_dict(blob["scaler"]["state_dict"])
    restore_rng(blob["rng"], mix_gen, dataset)


def latest_full_step(name: str) -> int:
    best = 0
    folder = ROOT / "checkpoints"
    paths = sorted(folder.glob(f"{name}_step*.pt"), key=lambda path: int(path.stem.rsplit("_step", 1)[-1]), reverse=True)
    for path in paths:
        step_text = path.stem.rsplit("_step", 1)[-1]
        if not step_text.isdigit():
            continue
        step = int(step_text)
        if step <= best:
            continue
        try:
            blob = torch.load(path, map_location="cpu", weights_only=False)
        except Exception:
            continue
        if checkpoint_is_full(blob) and blob.get("name") == name and int(blob["step"]) == step:
            best = step
            break
    return best


def _device() -> torch.device:
    if not torch.cuda.is_available():
        raise SystemExit("the 20,000-step trainer needs the 4090")
    return torch.device("cuda")


def _frontend():
    frontend = load_frontend_config(ROOT / "data" / "manifests" / "loopear_d_frontend.json")
    mean = torch.tensor(frontend["mean"], dtype=torch.float32, device=_device())
    std = torch.tensor(frontend["std"], dtype=torch.float32, device=_device())
    mel_bank = build_mel().to(_device()).eval()
    return mel_bank, mean, std


def smoke_step(name: str, build: Callable[[], nn.Module], loss_fn: Callable[..., dict[str, torch.Tensor]], use_mix: bool, mel_bank, mean, std) -> float:
    batch = 4
    device = _device()
    waves = torch.randn(batch, spec_mod.CROP_SAMPLES, device=device)
    frame_valid = torch.ones(batch, spec_mod.N_FRAMES, dtype=torch.bool, device=device)
    frame_valid[:, -2:] = False
    set_seed(SEED)
    model = build().to(device)
    opt = torch.optim.AdamW(model.student_parameters(), lr=float(spec_mod.LR), weight_decay=WEIGHT_DECAY, betas=(0.9, 0.999))
    scaler = torch.amp.GradScaler("cuda", enabled=False)
    mix_gen = torch.Generator().manual_seed(SEED + 11)
    dataset = type("CropState", (), {})()
    dataset.generator = torch.Generator().manual_seed(SEED + 17)
    dataset._draw = 0
    mel = _BOX.mels_from_waves(waves, frame_valid, mel_bank, mean, std)
    mix_mel = None
    mix_valid = None
    mix_rows = None
    mix_partners = None
    if use_mix:
        mix_rows, mix_partners = _BOX.mix_selection(batch, mix_gen)
        if int(mix_rows.numel()) == 0:
            mix_rows = torch.zeros(1, dtype=torch.long, device=device)
            mix_partners = torch.ones(1, dtype=torch.long, device=device)
        mixed, _scale, _snr = _BOX.mix_selected_waveforms(waves, mix_rows, mix_partners, mix_gen)
        mix_valid = frame_valid[mix_rows] | frame_valid[mix_partners]
        mix_mel = _BOX.mels_from_waves(mixed, mix_valid, mel_bank, mean, std)
    model.train()
    with torch.amp.autocast("cuda", dtype=torch.bfloat16):
        if use_mix:
            out = loss_fn(model, mel, frame_valid, step=0, mix_mel=mix_mel, mix_frame_valid=mix_valid, mix_rows=mix_rows, mix_partners=mix_partners)
        else:
            out = loss_fn(model, mel, frame_valid)
    finite = bool(torch.isfinite(out["loss"]).all())
    loss = float(out["loss"].detach().float().cpu())
    if finite:
        opt.zero_grad(set_to_none=True)
        scaler.scale(out["loss"]).backward()
        scaler.unscale_(opt)
        torch.nn.utils.clip_grad_norm_(model.student_parameters(), GRAD_CLIP)
        scaler.step(opt)
        scaler.update()
        model.ema_update(ema_at(0, STEPS))
    dataset._draw = batch
    payload = capture_checkpoint(model, opt, scaler, mix_gen, dataset, 1, name, batch)
    payload["finite"] = finite
    payload["loss"] = loss
    _BOX.save_torch(ROOT / "checkpoints" / f"{name}_step1.pt", payload)
    line = f"{name} step 1 loss {loss} finite {finite} batch {batch}"
    print(line, flush=True)
    print(json.dumps({"checkpoint": 1, "finite": finite, "full_state": True, "name": name}), flush=True)
    log_path = ROOT / "results" / "smoke.log"
    log_path.parent.mkdir(parents=True, exist_ok=True)
    with log_path.open("a", encoding="utf-8") as handle:
        handle.write(line + "\n")
    _BOX.note_progress(name, 1, loss, finite)
    del model, opt, scaler
    gc.collect()
    torch.cuda.empty_cache()
    if not finite:
        raise SystemExit(f"{name} smoke step is non-finite")
    return loss


def smoke_main() -> None:
    os.environ.setdefault("HF_HUB_CACHE", str(ROOT / "hf-cache"))
    os.environ["LOOPEAR_WORKERS"] = "0"
    os.environ["LOOPEAR_LOAD_THREADS"] = "4"
    torch.set_num_threads(1)
    torch.backends.cudnn.benchmark = True
    spec_mod.LR = float(os.environ.get("LOOPEAR_LR", "0.0006"))
    grid = apply_four_second_grid()
    if spec_mod.N_FRAMES != 400 or spec_mod.GRID_T != 100 or spec_mod.CROP_SAMPLES != 64000:
        raise SystemExit(f"4.0 s grid did not apply: {grid}")
    mel_bank, mean, std = _frontend()
    attention = smoke_step("smoke_attn", _BOX.attention_builder, causal_step_loss, False, mel_bank, mean, std)
    slot = smoke_step("smoke_slot", _BOX.slot_builder, slot_step_loss, True, mel_bank, mean, std)
    _BOX.write_json(
        ROOT / "results" / "smoke_20000.json",
        {"attention_loss": attention, "ok": True, "slot_loss": slot, "utc": datetime.now(timezone.utc).isoformat()},
    )


def train_run(name: str, rows, mel_bank, mean, std, build, loss_fn, use_mix: bool) -> dict[str, Any]:
    resume_step = latest_full_step(name)
    if resume_step >= STEPS:
        print(json.dumps({"skip": name, "step": resume_step}), flush=True)
        return {"aborted": False, "completed": resume_step, "name": name}
    if resume_step:
        print(json.dumps({"resume_full_state": name, "step": resume_step}), flush=True)
    set_seed(SEED)
    device = _device()
    model = build().to(device)
    opt = torch.optim.AdamW(model.student_parameters(), lr=float(spec_mod.LR), weight_decay=WEIGHT_DECAY, betas=(0.9, 0.999))
    scaler = torch.amp.GradScaler("cuda", enabled=False)
    mix_gen = torch.Generator().manual_seed(SEED + 404)
    loader = _BOX.make_loader(rows, BATCH, STEPS, SEED, 0, resume_step)
    if resume_step:
        blob = torch.load(ROOT / "checkpoints" / f"{name}_step{resume_step}.pt", map_location="cpu", weights_only=False)
        restore_checkpoint(model, opt, scaler, mix_gen, loader.dataset, blob, name, resume_step)
        print(
            json.dumps(
                {
                    "crops": "restored",
                    "optimizer": "restored",
                    "order_head": "restored",
                    "predictor": "restored",
                    "resume": name,
                    "scaler": "restored",
                    "step": resume_step,
                    "teacher": "restored",
                }
            ),
            flush=True,
        )
    if os.environ.get("LOOPEAR_COMPILE") == "1" and use_mix:
        model.encoder = torch.compile(model.encoder)
    log_path = ROOT / "results" / f"{name}.jsonl"
    log_path.parent.mkdir(parents=True, exist_ok=True)
    if resume_step:
        _BOX.trim_log(log_path, resume_step)
    aborted = False
    completed = resume_step
    with log_path.open("a" if resume_step else "w", encoding="utf-8") as handle:
        for offset, (waves, frame_valid) in enumerate(loader):
            step = resume_step + offset
            waves = waves.to(device, non_blocking=False)
            frame_valid = frame_valid.to(device, non_blocking=False)
            mel = _BOX.mels_from_waves(waves, frame_valid, mel_bank, mean, std)
            mix_mel = None
            mix_valid = None
            mix_rows = None
            mix_partners = None
            if use_mix:
                mix_rows, mix_partners = _BOX.mix_selection(int(waves.shape[0]), mix_gen)
                if int(mix_rows.numel()) > 0:
                    mixed, _scale, _snr = _BOX.mix_selected_waveforms(waves, mix_rows, mix_partners, mix_gen)
                    mix_valid = frame_valid[mix_rows] | frame_valid[mix_partners]
                    mix_mel = _BOX.mels_from_waves(mixed, mix_valid, mel_bank, mean, std)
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
            momentum = ema_at(step, STEPS)
            if finite:
                opt.zero_grad(set_to_none=True)
                scaler.scale(out["loss"]).backward()
                scaler.unscale_(opt)
                grad_norm = preclip_grad_norm(model.student_parameters())
                if update_allowed(grad_norm):
                    torch.nn.utils.clip_grad_norm_(model.student_parameters(), GRAD_CLIP)
                    scaler.step(opt)
                    scaler.update()
                    model.ema_update(momentum)
                else:
                    opt.zero_grad(set_to_none=True)
                    scaler.update()
                    finite = False
            else:
                opt.zero_grad(set_to_none=True)
                scaler.update()
                out = {key: value.detach() if torch.is_tensor(value) else value for key, value in out.items()}
                torch.cuda.empty_cache()
            finished = step + 1
            completed = finished
            row = _BOX.record_of(out, step, lr, momentum, grad_norm)
            row["batch"] = BATCH
            row["finite"] = int(finite)
            row["workers"] = 0
            handle.write(json.dumps(row, sort_keys=True) + "\n")
            handle.flush()
            _BOX.note_progress(name, finished, row.get("loss"), finite)
            if finished % 10 == 0 or finished == 1 or finished == 50 or not finite:
                print(f"{name} step {finished} loss {row.get('loss')} finite {finite} batch {BATCH}", flush=True)
            if finished == 50:
                step50 = {"batch": BATCH, "finite": bool(finite), "loss": row.get("loss"), "name": name, "step": 50}
                _BOX.write_json(ROOT / "results" / f"{name}_step50.json", step50)
            save_final = False
            if finished == STEPS:
                save_final = weights_are_finite(model)
            save_periodic = finite and finished % SAVE_EVERY_STEPS == 0 and finished != STEPS
            if save_final or save_periodic:
                payload = capture_checkpoint(model, opt, scaler, mix_gen, loader.dataset, finished, name, BATCH)
                _BOX.save_torch(ROOT / "checkpoints" / f"{name}_step{finished}.pt", payload)
                print(json.dumps({"checkpoint": finished, "full_state": True, "name": name}), flush=True)
    del model, opt, scaler, loader
    gc.collect()
    torch.cuda.empty_cache()
    return {"aborted": aborted, "completed": int(completed), "name": name}


def main() -> None:
    if os.environ.get("LOOPEAR_20000_SMOKE") == "1":
        smoke_main()
        return
    os.environ.setdefault("HF_HUB_CACHE", str(ROOT / "hf-cache"))
    os.environ["LOOPEAR_WORKERS"] = "0"
    os.environ["LOOPEAR_LOAD_THREADS"] = "4"
    torch.set_num_threads(1)
    torch.backends.cudnn.benchmark = True
    grid = apply_four_second_grid()
    if spec_mod.N_FRAMES != 400 or spec_mod.GRID_T != 100 or spec_mod.CROP_SAMPLES != 64000:
        raise SystemExit(f"4.0 s grid did not apply: {grid}")
    spec_mod.LR = float(os.environ.get("LOOPEAR_LR", "0.0006"))
    print(
        json.dumps(
            {
                "batch": BATCH,
                "compile_slots": os.environ.get("LOOPEAR_COMPILE") == "1",
                "dataloader": "waveform",
                "grid": grid,
                "load_threads": 4,
                "lr": float(spec_mod.LR),
                "mel": "cuda_once_per_batch",
                "runs": [name for name, *_rest in RUNS],
                "sharing": "none",
                "steps": STEPS,
                "workers": 0,
            }
        ),
        flush=True,
    )
    rows = _BOX.load_rows()
    absent = [int(row["freesound_id"]) for row in rows if not audio_path(_BOX.AUDIO_ROOT, row).exists()]
    if absent:
        _BOX.extract_h20(rows)
    mel_bank, mean, std = _frontend()
    _BOX.write_json(
        ROOT / "results" / "plan.json",
        {
            "batch": BATCH,
            "background_slot": False,
            "dropped_run": "run2_slot",
            "dropped_reason": "repeated non-finite loss",
            "grad_clip": GRAD_CLIP,
            "huge_grad_norm": HUGE_GRAD_NORM,
            "load_threads": 4,
            "lr": float(spec_mod.LR),
            "runs": [name for name, *_rest in RUNS],
            "steps": STEPS,
            "warm_start": False,
            "workers": 0,
        },
    )
    print(json.dumps({"drop": "run2_slot", "reason": "repeated non-finite loss"}), flush=True)
    for name, _kind, build, loss_fn, use_mix in RUNS:
        if train_run(name, rows, mel_bank, mean, std, build, loss_fn, use_mix)["aborted"]:
            return
    _BOX.write_json(
        ROOT / "results" / "train_done.json",
        {"box_eval": False, "finished_at": datetime.now(timezone.utc).isoformat(), "steps": STEPS},
    )


def silent_nce(model: nn.Module, mel: torch.Tensor, frame_valid: torch.Tensor, kind: str) -> torch.Tensor:
    if kind == "attention":
        visible = visible_from_frames(frame_valid)
        student, _summary = model.encoder(mel, visible)
        teacher, _teacher = model.teacher_encoder(mel, visible)
        _total, info = exp1_loss(
            frequency_pool(student),
            frequency_pool(teacher),
            model.predictor.heads,
            horizons=model.predictor.horizons,
        )
        return info["nce"]
    return slot_predictive_nce(model, mel, frame_valid)


if __name__ == "__main__":
    main()
