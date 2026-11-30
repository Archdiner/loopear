import importlib.util
import json
import subprocess
import sys
import time
from pathlib import Path

import torch


def _load_guard():
    path = Path(__file__).with_name("akash_guard.py")
    spec = importlib.util.spec_from_file_location("akash_guard_runtime", path)
    if spec is None or spec.loader is None:
        raise ImportError(path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


guard = _load_guard()
STORE = Path("/cursor/stores/bc-01a213ed-7a8a-7981-b509-7012340964c4/internal/akash-20000")
CHECKPOINTS = STORE / "checkpoints"
SMOKE = STORE / "smoke"
FINALS = (
    "run1_attn_step20000.pt",
    "run2_slot_step20000.pt",
    "run3_convglu_step20000.pt",
)
RUNS = ("run1_attn", "run2_slot", "run3_convglu")
HOURS = 48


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


def launch(host: str, port: int, dseq: str, smoke: bool) -> None:
    payload = {
        "CC": "gcc",
        "CXX": "g++",
        "HF_HUB_CACHE": "/workspace/loopear/hf-cache",
        "LOOPEAR_BATCH": "256",
        "LOOPEAR_COMPILE": "1",
        "LOOPEAR_DSEQ": str(dseq),
        "LOOPEAR_LOAD_THREADS": "4",
        "LOOPEAR_LR": "0.0006",
        "LOOPEAR_SAVE_EVERY": "100",
        "LOOPEAR_STEPS": "20000",
        "LOOPEAR_WORKERS": "0",
        "MKL_NUM_THREADS": "1",
        "OMP_NUM_THREADS": "1",
        "PYTHONPATH": "/workspace/loopear",
    }
    if smoke:
        payload["LOOPEAR_20000_SMOKE"] = "1"
    command = (
        "/opt/conda/bin/python - << 'PY'\n"
        "import json, os, subprocess\n"
        "from pathlib import Path\n"
        "env = os.environ.copy()\n"
        f"env.update(json.loads({json.dumps(json.dumps(payload))}))\n"
        "log = open('/workspace/loopear/run.log', 'ab', buffering=0)\n"
        "proc = subprocess.Popen(['/opt/conda/bin/python', '-u', 'scripts/train_akash_20000.py'], cwd='/workspace/loopear', env=env, stdout=log, stderr=subprocess.STDOUT, start_new_session=True)\n"
        "Path('/workspace/loopear/train.pid').write_text(str(proc.pid))\n"
        "print(proc.pid)\n"
        "PY"
    )
    text = guard.ssh_text(host, port, command, 30)
    log(f"launch smoke={smoke} {text.strip().splitlines()[-1][:80] if text.strip() else 'silent'}")


def alive(host: str, port: int) -> str:
    text = guard.ssh_text(
        host,
        port,
        "stat=$(ps -p $(cat /workspace/loopear/train.pid) -o stat= 2>/dev/null || echo GONE); case $stat in Z*|GONE) echo DEAD;; *) echo ALIVE;; esac",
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
        if name.isdigit() or "/" in name:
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
    for name in ("torch", "cuda", "numpy", "python", "mix", "crop", "crop_draw"):
        if name not in rng:
            return False
    return True


def copy_named(host: str, port: int, directory: str, name: str, dest: Path, remote_size: int | None = None) -> bool:
    try:
        if dest.exists() and remote_size is not None and dest.stat().st_size == remote_size and remote_size > 0:
            return True
        if dest.exists() and remote_size is not None and dest.stat().st_size != remote_size:
            dest.unlink()
    except OSError as exc:
        log(f"store stat failed {name} errno {getattr(exc, 'errno', None)}")
        return False
    return guard.pull_named(host, port, directory, name, dest)


def write_heartbeat(dseq: str, beat: dict, last_copy: str) -> None:
    payload = {
        "dseq": str(dseq),
        "finite": beat.get("finite"),
        "last_successful_copy_utc": last_copy,
        "loss": beat.get("loss"),
        "step": beat.get("step"),
    }
    text = json.dumps(payload, indent=2, sort_keys=True) + "\n"
    path = STORE / "heartbeat.json"
    last = None
    for attempt in range(8):
        try:
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(text, encoding="utf-8")
            return
        except OSError as exc:
            last = exc
            time.sleep(min(2 ** attempt, 8))
    log(f"heartbeat write failed errno {getattr(last, 'errno', None)}")


def read_remote_heartbeat(host: str, port: int) -> dict:
    text = guard.ssh_text(host, port, "cat /workspace/loopear/results/heartbeat.json 2>/dev/null || true", 20)
    start = text.find("{")
    end = text.rfind("}")
    if start < 0 or end <= start:
        return {}
    try:
        payload = json.loads(text[start : end + 1])
    except json.JSONDecodeError:
        return {}
    return payload if isinstance(payload, dict) else {}


def step50_failed(host: str, port: int) -> str:
    text = guard.ssh_text(
        host,
        port,
        "python3 - << 'PY'\n"
        "import json\n"
        "from pathlib import Path\n"
        "root = Path('/workspace/loopear/results')\n"
        "bad = []\n"
        "for name in ('run1_attn', 'run2_slot', 'run3_convglu'):\n"
        "    path = root / f'{name}_step50.json'\n"
        "    if not path.exists():\n"
        "        continue\n"
        "    row = json.loads(path.read_text())\n"
        "    if row.get('finite') is False:\n"
        "        bad.append(name)\n"
        "print(','.join(bad))\n"
        "PY",
        25,
    )
    for line in text.splitlines():
        row = line.strip()
        if row and "locale" not in row and not row.startswith("bash"):
            return row
    return ""


def finals_ready() -> bool:
    for name in FINALS:
        path = CHECKPOINTS / name
        try:
            if not path.exists() or path.stat().st_size <= 1_000_000 or not file_is_full(path):
                return False
        except OSError:
            return False
    return True


def prune_box(host: str, port: int, sizes: dict[str, int]) -> None:
    grouped: dict[str, list[tuple[int, str, int]]] = {name: [] for name in RUNS}
    for name, size in sizes.items():
        for run in RUNS:
            marker = f"{run}_step"
            if name.startswith(marker) and name.endswith(".pt"):
                step_text = name[len(marker) : -3]
                if step_text.isdigit():
                    grouped[run].append((int(step_text), name, size))
    for items in grouped.values():
        items.sort()
        if len(items) <= 2:
            continue
        for _step, name, size in items[:-2]:
            dest = CHECKPOINTS / name
            try:
                stored = dest.exists() and dest.stat().st_size == size
            except OSError:
                stored = False
            if not stored:
                continue
            guard.ssh_text(host, port, f"rm -f /workspace/loopear/checkpoints/{name}", 20)
            log(f"pruned box copy {name}")


def copy_progress(host: str, port: int) -> bool:
    copied = False
    sizes = remote_sizes(host, port)
    stable = set(guard.stable_checkpoints(host, port))
    for name in sorted(stable):
        if copy_named(host, port, "/workspace/loopear/checkpoints", name, CHECKPOINTS / name, sizes.get(name)):
            copied = True
    try:
        names = guard.remote_names(host, port, "/workspace/loopear/results")
    except OSError:
        names = []
    for name in names:
        if name in {"heartbeat.json", "heartbeat.jsonl", "plan.json", "train_done.json", "smoke.log", "smoke_20000.json"} or (
            name.startswith("run") and (name.endswith(".json") or name.endswith(".jsonl"))
        ):
            if copy_named(host, port, "/workspace/loopear/results", name, STORE / "results" / name, None):
                copied = True
    if copy_named(host, port, "/workspace/loopear", "run.log", STORE / "run.log", None):
        copied = True
    if copied:
        prune_box(host, port, remote_sizes(host, port))
    return copied


def smoke_ready(host: str, port: int) -> bool:
    sizes = remote_sizes(host, port)
    needed = ("smoke_attn_step1.pt", "smoke_slot_step1.pt")
    if any(name not in sizes or sizes[name] < 1_000_000 for name in needed):
        return False
    text = guard.ssh_text(host, port, "test -s /workspace/loopear/results/smoke.log && test -s /workspace/loopear/results/smoke_20000.json && echo READY", 20)
    if "READY" not in text:
        return False
    for name in needed:
        dest = SMOKE / name
        if not copy_named(host, port, "/workspace/loopear/checkpoints", name, dest, sizes[name]):
            return False
        if not file_is_full(dest):
            log(f"smoke checkpoint {name} is not full state")
            return False
        blob = torch.load(dest, map_location="cpu", weights_only=False)
        if blob.get("finite") is not True:
            log(f"smoke checkpoint {name} is non-finite")
            return False
    for name in ("smoke.log", "smoke_20000.json"):
        if not copy_named(host, port, "/workspace/loopear/results", name, SMOKE / name, None):
            return False
    row = json.loads((SMOKE / "smoke_20000.json").read_text(encoding="utf-8"))
    return row.get("ok") is True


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


def watch(lease: dict, host: str, port: int) -> bool:
    guard.TRAINING = True
    last_copy = ""
    last_beat: dict = {}
    relaunch = 0
    should_close = False
    try:
        while True:
            beat = {}
            copied = False
            try:
                beat = read_remote_heartbeat(host, port) or last_beat
                copied = copy_progress(host, port)
            except OSError as exc:
                log(f"copy failed errno {getattr(exc, 'errno', None)}; lease stays up")
                time.sleep(10)
                continue
            if beat:
                last_beat = beat
            if copied:
                last_copy = guard.utc_now()
            write_heartbeat(lease["dseq"], beat, last_copy)
            failed = step50_failed(host, port)
            done = finals_ready()
            state_now = alive(host, port)
            log(f"step {beat.get('step')} name {beat.get('name')} finite {beat.get('finite')} copy {copied} alive {state_now} finals {done} step50 {failed}")
            if done:
                try:
                    copy_progress(host, port)
                except OSError as exc:
                    log(f"copy failed errno {getattr(exc, 'errno', None)}; lease stays up")
                    time.sleep(10)
                    continue
                if finals_ready():
                    should_close = True
                    break
            if failed:
                try:
                    copy_progress(host, port)
                except OSError as exc:
                    log(f"copy failed errno {getattr(exc, 'errno', None)}; closing after step 50")
                should_close = True
                log(f"step 50 is non-finite for {failed}")
                break
            if state_now == "no" and not done:
                text = guard.ssh_text(host, port, "test -s /workspace/loopear/results/train_done.json && echo DONE || echo OPEN", 20)
                if "DONE" in text:
                    time.sleep(15)
                    continue
                relaunch += 1
                if relaunch > 3:
                    log("trainer died repeatedly; lease stays up")
                    return False
                log(f"trainer died; relaunch {relaunch} from the latest full checkpoint")
                launch(host, port, lease["dseq"], False)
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
            try:
                (STORE / "lease.json").write_text(
                    json.dumps(
                        {
                            "cpu_milli": lease["cpu_milli"],
                            "dseq": lease["dseq"],
                            "hourly_usd": lease["hourly_usd"],
                            "readback_state": state,
                            "steps": 20000,
                        },
                        indent=2,
                    )
                    + "\n",
                    encoding="utf-8",
                )
            except OSError as exc:
                log(f"lease record failed errno {getattr(exc, 'errno', None)}")
            return state == "closed" and not found and finals_ready()
    return False


def run(attach_dseq: str = "") -> bool:
    STORE.mkdir(parents=True, exist_ok=True)
    CHECKPOINTS.mkdir(parents=True, exist_ok=True)
    SMOKE.mkdir(parents=True, exist_ok=True)
    (STORE / "results").mkdir(parents=True, exist_ok=True)
    if attach_dseq:
        existing = active_dseqs()
        if attach_dseq not in existing or any(item != attach_dseq for item in existing):
            log(f"refusing to attach; active deployments: {','.join(existing)}")
            return False
        lease = known_lease(attach_dseq)
        if lease["state"] != "active":
            log(f"attach lease state {lease['state']}")
            return False
        host, port = guard.wait_ssh_endpoint(lease["dseq"], lease["provider"], lease["gseq"], lease["oseq"])
        log(f"attached {lease['dseq']} cpu_milli {lease['cpu_milli']} hourly {lease['hourly_usd']}")
        return watch(lease, host, port)
    existing = active_dseqs()
    if existing:
        log(f"a deployment is already active: {','.join(existing)}")
        return False
    pubkey = guard.ensure_key()
    lease = guard.acquire(pubkey, HOURS)
    host, port = guard.wait_ssh_endpoint(lease["dseq"], lease["provider"], lease["gseq"], lease["oseq"])
    log(f"lease {lease['dseq']} cpu_milli {lease['cpu_milli']} hourly {lease['hourly_usd']}")
    prepare(host, port)
    launch(host, port, lease["dseq"], True)
    smoke_ok = False
    deadline = time.time() + 900
    while time.time() < deadline:
        try:
            smoke_ok = smoke_ready(host, port)
        except OSError as exc:
            log(f"smoke copy failed errno {getattr(exc, 'errno', None)}")
            smoke_ok = False
        if smoke_ok or alive(host, port) == "no":
            break
        time.sleep(10)
    if not smoke_ok:
        try:
            smoke_ok = smoke_ready(host, port)
        except OSError as exc:
            log(f"smoke copy failed errno {getattr(exc, 'errno', None)}")
    status, state = deployment_state(lease["dseq"])
    log(f"smoke lease readback {status} {state} ok {smoke_ok}")
    if not smoke_ok or state != "active":
        guard.close_deployment(lease["dseq"])
        status, state = deployment_state(lease["dseq"])
        log(f"smoke failure close readback {status} {state}")
        return False
    for _ in range(30):
        if alive(host, port) == "no":
            break
        time.sleep(2)
    launch(host, port, lease["dseq"], False)
    return watch(lease, host, port)


def main() -> None:
    attach = ""
    if len(sys.argv) == 3 and sys.argv[1] == "--attach":
        attach = sys.argv[2]
    elif len(sys.argv) != 1:
        raise SystemExit("usage: akash_20000_guard.py [--attach DSEQ]")
    if not run(attach):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
