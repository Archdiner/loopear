import importlib.util
import json
import subprocess
import sys
import time
from pathlib import Path

import torch


def _load_guard():
    path = Path(__file__).with_name("akash_guard.py")
    spec = importlib.util.spec_from_file_location("akash_guard_showdown", path)
    if spec is None or spec.loader is None:
        raise ImportError(path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


guard = _load_guard()
STORE = Path("/cursor/stores/bc-01a213ed-7a8a-7981-b509-7012340964c4/internal/akash-20000-showdown")
CHECKPOINTS = STORE / "checkpoints"
FINALS = ("run4_hybrid_slots_step20000.pt", "run5_attn_slots_step20000.pt")
RUNS = ("run4_hybrid_slots", "run5_attn_slots")
HOURS = 36


def log(message: str) -> None:
    if STORE not in guard.EXTRA_LOGS:
        guard.EXTRA_LOGS.append(STORE)
    guard.log(message)


def active_dseqs() -> list[str]:
    _status, view = guard.request("GET", "/v1/deployments?state=active")
    found: list[str] = []
    if not isinstance(view, dict):
        return found
    data = view.get("data") or {}
    rows = data.get("deployments") if isinstance(data, dict) else data
    if not isinstance(rows, list):
        return found
    for row in rows:
        if not isinstance(row, dict):
            continue
        dep = row.get("deployment") if isinstance(row.get("deployment"), dict) else row
        ident = dep.get("id") if isinstance(dep.get("id"), dict) else {}
        dseq = str(dep.get("dseq") or ident.get("dseq") or "")
        if dseq:
            found.append(dseq)
    return found


def deployment_state(dseq: str) -> tuple[int, str]:
    status, view = guard.request("GET", f"/v1/deployments/{dseq}")
    state = ""
    if isinstance(view, dict):
        state = str(((view.get("data") or {}).get("deployment") or {}).get("state") or "")
    return status, state


def known_lease(dseq: str) -> dict:
    status, view = guard.request("GET", f"/v1/deployments/{dseq}")
    if status != 200 or not isinstance(view, dict):
        raise RuntimeError(f"deployment read failed {status}")
    data = view.get("data") or {}
    rows = data.get("leases") or []
    if not rows or not isinstance(rows[0], dict):
        raise RuntimeError("deployment has no lease")
    row = rows[0]
    ident = row.get("id") or {}
    amount = str((row.get("price") or {}).get("amount") or "0")
    units = 4
    try:
        units = int(data["consoleSettings"]["definition"]["profiles"]["compute"]["trainer"]["resources"]["cpu"]["units"])
    except (KeyError, TypeError, ValueError):
        units = 4
    return {
        "cpu_milli": units * 1000,
        "dseq": str(ident.get("dseq") or dseq),
        "gseq": int(ident.get("gseq") or 0),
        "hourly_usd": guard.hourly_of(amount),
        "oseq": int(ident.get("oseq") or 0),
        "provider": str(ident.get("provider") or ""),
        "state": str(row.get("state") or ""),
    }


def sync_code(host: str, port: int) -> None:
    guard.ssh(host, port, "mkdir -p /workspace/loopear", timeout=30)
    tar = subprocess.Popen(
        [
            "tar",
            "czf",
            "-",
            "--exclude",
            ".git",
            "--exclude",
            "data/raw",
            "--exclude",
            "data/esc50_cache",
            "--exclude",
            "checkpoints",
            "--exclude",
            "results",
            "--exclude",
            "__pycache__",
            "--exclude",
            "hf-cache",
            "-C",
            str(guard.REPO),
            ".",
        ],
        stdout=subprocess.PIPE,
    )
    result = subprocess.run(
        ["timeout", "180", *guard.ssh_base(host, port), "tar xzf - -C /workspace/loopear"],
        stdin=tar.stdout,
        check=False,
        capture_output=True,
    )
    if tar.stdout:
        tar.stdout.close()
    tar.wait()
    if result.returncode != 0:
        raise RuntimeError("code sync failed")


def launch(host: str, port: int, dseq: str) -> None:
    payload = {
        "CC": "gcc",
        "CXX": "g++",
        "HF_HUB_CACHE": "/workspace/loopear/hf-cache",
        "LOOPEAR_BATCH": "256",
        "LOOPEAR_COMPILE": "0",
        "LOOPEAR_DSEQ": str(dseq),
        "LOOPEAR_LOAD_THREADS": "4",
        "LOOPEAR_LR": "0.0006",
        "LOOPEAR_STEPS": "20000",
        "LOOPEAR_WORKERS": "0",
        "MKL_NUM_THREADS": "1",
        "OMP_NUM_THREADS": "1",
        "PYTHONPATH": "/workspace/loopear",
    }
    command = (
        "/opt/conda/bin/python - << 'PY'\n"
        "import json, os, subprocess\n"
        "from pathlib import Path\n"
        "env = os.environ.copy()\n"
        f"env.update(json.loads({json.dumps(json.dumps(payload))}))\n"
        "log = open('/workspace/loopear/run.log', 'ab', buffering=0)\n"
        "Path('/workspace/loopear/results/smoke_showdown.json').unlink(missing_ok=True)\n"
        "proc = subprocess.Popen(['/opt/conda/bin/python', '-u', 'scripts/train_akash_showdown.py'], cwd='/workspace/loopear', env=env, stdout=log, stderr=subprocess.STDOUT, start_new_session=True)\n"
        "Path('/workspace/loopear/train.pid').write_text(str(proc.pid))\n"
        "print(proc.pid)\n"
        "PY"
    )
    text = guard.ssh_text(host, port, command, 30)
    log(f"launch {text.strip().splitlines()[-1][:80] if text.strip() else 'silent'}")


def alive(host: str, port: int) -> str:
    text = guard.ssh_text(
        host,
        port,
        "if [ -f /workspace/loopear/train.pid ]; then stat=$(ps -p $(cat /workspace/loopear/train.pid) -o stat= 2>/dev/null || echo GONE); else stat=GONE; fi; "
        "kids=$(ps -eo stat,cmd | grep train_akash_showdown.py | grep -v grep | grep -v 'stat,cmd' || true); "
        "case $stat in Z*|GONE) if [ -n \"$kids\" ]; then echo ALIVE; else echo DEAD; fi;; *) echo ALIVE;; esac",
        20,
    )
    if "ALIVE" in text:
        return "yes"
    if "DEAD" in text:
        return "no"
    return "unknown"


def remote_sizes(host: str, port: int) -> dict[str, int]:
    text = guard.ssh_text(host, port, "stat -c '%n %s' /workspace/loopear/checkpoints/*.pt 2>/dev/null || true", 30)
    found: dict[str, int] = {}
    for line in text.splitlines():
        parts = line.strip().split()
        if len(parts) != 2 or not parts[0].endswith(".pt"):
            continue
        name = parts[0].rsplit("/", 1)[-1]
        if not name.startswith(RUNS):
            continue
        try:
            found[name] = int(parts[1])
        except ValueError:
            continue
    return found


def file_is_full(path: Path) -> bool:
    try:
        blob = torch.load(path, map_location="cpu", weights_only=False)
    except Exception:
        return False
    rng = blob.get("rng")
    optimizer = blob.get("optimizer")
    scaler = blob.get("scaler")
    if not isinstance(blob.get("encoder"), dict) or not blob["encoder"]:
        return False
    if not isinstance(blob.get("teacher"), dict) or not blob["teacher"]:
        return False
    if not isinstance(blob.get("predictor"), dict) or not blob["predictor"]:
        return False
    if not isinstance(blob.get("order_head"), dict) or not blob["order_head"]:
        return False
    if not isinstance(optimizer, dict) or "state" not in optimizer:
        return False
    if not isinstance(scaler, dict) or "state_dict" not in scaler:
        return False
    if not isinstance(blob.get("step"), int):
        return False
    if not isinstance(rng, dict):
        return False
    for field in ("torch", "cuda", "numpy", "python", "mix", "crop", "crop_draw"):
        if field not in rng:
            return False
    return True


def copy_named(host: str, port: int, directory: str, name: str, dest: Path, remote_size: int | None) -> bool:
    try:
        if dest.exists() and remote_size is not None and dest.stat().st_size == remote_size and remote_size > 0:
            return True
        if dest.exists() and remote_size is not None and dest.stat().st_size != remote_size:
            dest.unlink()
    except OSError as exc:
        log(f"store stat failed {name} errno {getattr(exc, 'errno', None)}")
        return False
    return guard.pull_named(host, port, directory, name, dest)


def finals_ready() -> bool:
    for name in FINALS:
        path = CHECKPOINTS / name
        try:
            if not path.exists() or path.stat().st_size <= 1_000_000 or not file_is_full(path):
                return False
        except OSError:
            return False
    return True


def copy_progress(host: str, port: int, stable: dict[str, int]) -> bool:
    copied = False
    for name, size in stable.items():
        dest = CHECKPOINTS / name
        if not copy_named(host, port, "/workspace/loopear/checkpoints", name, dest, size):
            return copied
        if not file_is_full(dest):
            log(f"{name} is not full state yet")
            try:
                dest.unlink()
            except OSError:
                pass
            continue
        copied = True
    for name in ("plan.json", "smoke_showdown.json", "train_done.json", "run4_hybrid_slots.jsonl", "run5_attn_slots.jsonl"):
        copy_named(host, port, "/workspace/loopear/results", name, STORE / "results" / name, None)
    return copied


def prune_box(host: str, port: int, sizes: dict[str, int]) -> None:
    grouped: dict[str, list[tuple[int, str, int]]] = {name: [] for name in RUNS}
    for name, size in sizes.items():
        for run in RUNS:
            marker = f"{run}_step"
            if name.startswith(marker) and name.endswith(".pt"):
                step_text = name[len(marker) : -3]
                if step_text.isdigit():
                    grouped[run].append((int(step_text), name, size))
    remove: list[str] = []
    for items in grouped.values():
        items.sort()
        if len(items) <= 2:
            continue
        for _step, name, size in items[:-2]:
            dest = CHECKPOINTS / name
            try:
                stored = dest.exists() and dest.stat().st_size == size and file_is_full(dest)
            except OSError:
                stored = False
            if stored:
                remove.append(name)
    if not remove:
        return
    command = "cd /workspace/loopear/checkpoints && rm -f " + " ".join(remove)
    guard.ssh(host, port, command, 30)
    log(f"pruned {' '.join(remove)}")


def smoke_failed(host: str, port: int) -> bool:
    text = guard.ssh_text(host, port, "cat /workspace/loopear/results/smoke_showdown.json 2>/dev/null || true", 20)
    start = text.find("{")
    end = text.rfind("}")
    if start < 0 or end <= start:
        return False
    try:
        payload = json.loads(text[start : end + 1])
    except json.JSONDecodeError:
        return False
    return payload.get("ok") is False


def prepare(host: str, port: int) -> None:
    ready = False
    for _ in range(30):
        if "READY" in guard.ssh_text(host, port, "test -f /workspace/ssh-ready && echo READY", 20):
            ready = True
            break
        time.sleep(10)
    if not ready:
        raise RuntimeError("ssh never became ready")
    gpu = guard.ssh_text(host, port, "nvidia-smi --query-gpu=name --format=csv,noheader", 30)
    if "RTX 4090" not in gpu:
        raise RuntimeError(f"gpu is {gpu.strip()[:120]}")
    guard.install_python(host, port)
    sync_code(host, port)


def record_lease(lease: dict, state: str) -> None:
    path = STORE / "lease.json"
    try:
        path.write_text(
            json.dumps(
                {
                    "cpu_milli": lease.get("cpu_milli"),
                    "dseq": str(lease["dseq"]),
                    "hourly_usd": lease.get("hourly_usd"),
                    "readback_state": state,
                    "steps": 20000,
                },
                indent=2,
                sort_keys=True,
            )
            + "\n",
            encoding="utf-8",
        )
    except OSError as exc:
        log(f"lease record failed errno {getattr(exc, 'errno', None)}")


def watch(lease: dict, host: str, port: int) -> bool:
    guard.TRAINING = True
    relaunch = 0
    seen: dict[str, int] = {}
    stable: dict[str, int] = {}
    should_close = False
    try:
        while True:
            status, state = deployment_state(lease["dseq"])
            if state != "active":
                log(f"lease left the active state {status} {state}")
                return False
            try:
                sizes = remote_sizes(host, port)
            except OSError as exc:
                log(f"copy failed errno {getattr(exc, 'errno', None)}; lease stays up")
                time.sleep(10)
                continue
            for name, size in sizes.items():
                if seen.get(name) == size and size > 1_000_000:
                    stable[name] = size
                seen[name] = size
            try:
                copy_progress(host, port, stable)
                prune_box(host, port, sizes)
            except OSError as exc:
                log(f"copy failed errno {getattr(exc, 'errno', None)}; lease stays up")
                time.sleep(10)
                continue
            if finals_ready():
                should_close = True
                break
            state_now = alive(host, port)
            heart = guard.ssh_text(
                host,
                port,
                "cat /workspace/loopear/results/run4_hybrid_slots_heartbeat.json /workspace/loopear/results/run5_attn_slots_heartbeat.json 2>/dev/null || true",
                20,
            )
            log(f"alive {state_now} finals False bytes {sum(sizes.values())} {heart.strip().replace(chr(10), ' ')[:240]}")
            if state_now == "no":
                if smoke_failed(host, port):
                    log("smoke check failed; lease stays up")
                    return False
                done_text = guard.ssh_text(host, port, "test -s /workspace/loopear/results/train_done.json && echo DONE || echo OPEN", 20)
                if "DONE" in done_text:
                    time.sleep(15)
                    continue
                relaunch += 1
                if relaunch > 3:
                    log("trainer died repeatedly; lease stays up")
                    return False
                log(f"trainer died; relaunch {relaunch}")
                launch(host, port, lease["dseq"])
            time.sleep(20)
    finally:
        if should_close:
            guard.close_deployment(lease["dseq"])
            status, state = deployment_state(lease["dseq"])
            found = active_dseqs()
            for _ in range(6):
                if state == "closed" and not found:
                    break
                time.sleep(5)
                status, state = deployment_state(lease["dseq"])
                found = active_dseqs()
            log(f"readback {status} {state} active {found}")
            record_lease(lease, state)
            return state == "closed" and not found and finals_ready()
    return False


def run(attach_dseq: str = "") -> bool:
    STORE.mkdir(parents=True, exist_ok=True)
    CHECKPOINTS.mkdir(parents=True, exist_ok=True)
    (STORE / "results").mkdir(parents=True, exist_ok=True)
    if attach_dseq:
        existing = active_dseqs()
        if attach_dseq not in existing:
            log(f"refusing to attach; active deployments: {','.join(existing)}")
            return False
        lease = known_lease(attach_dseq)
        if lease["state"] != "active":
            log(f"attach lease state {lease['state']}")
            return False
        host, port = guard.wait_ssh_endpoint(lease["dseq"], lease["provider"], lease["gseq"], lease["oseq"])
        log(f"attached {lease['dseq']} cpu_milli {lease['cpu_milli']} hourly {lease['hourly_usd']}")
        sync_code(host, port)
        launch(host, port, lease["dseq"])
        return watch(lease, host, port)
    existing = active_dseqs()
    if existing:
        log(f"a deployment is already active: {','.join(existing)}")
        return False
    pubkey = guard.ensure_key()
    lease = guard.acquire(pubkey, HOURS)
    if float(lease["hourly_usd"]) > 0.40:
        guard.close_deployment(lease["dseq"])
        raise RuntimeError(f"bid {lease['hourly_usd']} is above $0.40/hr")
    host, port = guard.wait_ssh_endpoint(lease["dseq"], lease["provider"], lease["gseq"], lease["oseq"])
    log(f"lease {lease['dseq']} cpu_milli {lease['cpu_milli']} hourly {lease['hourly_usd']}")
    record_lease(lease, "active")
    prepare(host, port)
    launch(host, port, lease["dseq"])
    return watch(lease, host, port)


def main() -> None:
    attach = ""
    if len(sys.argv) == 3 and sys.argv[1] == "--attach":
        attach = sys.argv[2]
    elif len(sys.argv) != 1:
        raise SystemExit("usage: akash_showdown_guard.py [--attach DSEQ]")
    if not run(attach):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
