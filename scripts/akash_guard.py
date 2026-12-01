import importlib.util
import json
import os
import shutil
import signal
import ssl
import subprocess
import sys
import time
import urllib.error
import urllib.request
from datetime import datetime, timezone
from decimal import Decimal
from pathlib import Path

def _load_budget():
    path = Path("/agent/repos/loopear/loopear/d/budget.py")
    spec = importlib.util.spec_from_file_location("loopear_budget", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


budget = _load_budget()
MATCHED_STEPS = budget.MATCHED_STEPS
SAVE_EVERY = budget.SAVE_EVERY
price_under_ceiling = budget.price_under_ceiling
smoke_record_ok = budget.smoke_record_ok

KEY_PATH = Path("/cursor/stores/bc-01a213ed-7a8a-7981-b509-7012340964c4/internal/akash/api-key")
STORE = Path("/cursor/stores/bc-01a213ed-7a8a-7981-b509-7012340964c4")
SMOKE_DIR = STORE / "internal" / "akash-smoke"
REAL_DIR = STORE / "internal" / "akash-rerun"
REPO = Path("/agent/repos/loopear")
STATE = Path("/tmp/loopear-rerun")
BASE = "https://console-api.akash.network"
UA = "Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/131.0.0.0 Safari/537.36"
IMAGE = "pytorch/pytorch:2.6.0-cuda12.4-cudnn9-runtime"
PRICE_UACT = 657
SMOKE_CHECKS = (
    "lease_4090_under_40_cents",
    "ssh_up",
    "nvidia_smi_rtx_4090",
    "attention_step_finite",
    "slot_step_finite",
    "checkpoint_and_log_on_box",
    "copied_to_store",
    "lease_closed_readback",
)

ACTIVE: dict[str, str] = {}
TRAINING = False
EXTRA_LOGS: list[Path] = []
RUN_NAMES = ("run1_ctrl_256", "run2_slot_warm", "run3_slot_bg", "run4_convglu_slot")
TABLE_PATH = STORE / "docs" / "akash-1000-table.md"
PARTIAL_BOX = REAL_DIR / "box"
SCALE_DIR = STORE / "internal" / "akash-5000"
SCALE_CHECKPOINTS = SCALE_DIR / "checkpoints"
FINAL_CHECKPOINTS = tuple(f"{name}_step5000.pt" for name in RUN_NAMES)


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def log(message: str) -> None:
    if "ac.sk." in message:
        message = "redacted"
    line = f"{utc_now()} {message}"
    print(line, flush=True)
    for folder in (SMOKE_DIR, REAL_DIR, *EXTRA_LOGS):
        try:
            folder.mkdir(parents=True, exist_ok=True)
            with (folder / "guard.log").open("a", encoding="utf-8") as handle:
                handle.write(line + "\n")
        except OSError:
            pass


def key() -> str:
    value = KEY_PATH.read_text(encoding="utf-8").strip()
    if not value.startswith("ac.sk.") or len(value.split()) != 1:
        raise SystemExit("api key file is not a console key")
    return value


def scrub(obj):
    if isinstance(obj, dict):
        return {k: ("<redacted>" if any(word in k.lower() for word in ("key", "token", "jwt")) else scrub(v)) for k, v in obj.items()}
    if isinstance(obj, list):
        return [scrub(v) for v in obj]
    if isinstance(obj, str) and (obj.startswith("ac.sk.") or obj.count(".") == 2 and obj.startswith("eyJ")):
        return "<redacted>"
    return obj


def request(method: str, path: str, body: dict | None = None, timeout: int = 120) -> tuple[int, dict | str]:
    data = None if body is None else json.dumps(body).encode()
    req = urllib.request.Request(
        BASE + path,
        data=data,
        method=method,
        headers={
            "x-api-key": key(),
            "Accept": "application/json",
            "Content-Type": "application/json",
            "User-Agent": UA,
        },
    )
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            raw = resp.read().decode()
            status = resp.status
    except urllib.error.HTTPError as exc:
        raw = exc.read().decode()
        status = exc.code
    try:
        parsed = json.loads(raw) if raw else {}
    except json.JSONDecodeError:
        parsed = raw[:500]
    return status, parsed


def sdl_text(pubkey: str, cpu_units: int) -> str:
    return f"""version: "2.0"
services:
  trainer:
    image: {IMAGE}
    env:
      - "SSH_PUBKEY={pubkey}"
    command:
      - bash
      - -lc
    args:
      - |
        set -eu
        export DEBIAN_FRONTEND=noninteractive
        apt-get update -qq
        apt-get install -y -qq openssh-server git rsync curl ca-certificates libsndfile1
        mkdir -p /root/.ssh /run/sshd /workspace
        printf '%s\\n' "$SSH_PUBKEY" > /root/.ssh/authorized_keys
        chmod 700 /root/.ssh
        chmod 600 /root/.ssh/authorized_keys
        grep -q '^PermitRootLogin' /etc/ssh/sshd_config || echo 'PermitRootLogin prohibit-password' >> /etc/ssh/sshd_config
        grep -q '^PasswordAuthentication' /etc/ssh/sshd_config || echo 'PasswordAuthentication no' >> /etc/ssh/sshd_config
        ssh-keygen -A
        /usr/sbin/sshd
        echo SSH_READY >/workspace/ssh-ready
        exec sleep infinity
    expose:
      - port: 22
        as: 22
        to:
          - global: true
profiles:
  compute:
    trainer:
      resources:
        cpu:
          units: {cpu_units}
        memory:
          size: 8Gi
        storage:
          - size: 10Gi
        gpu:
          units: 1
          attributes:
            vendor:
              nvidia:
                - model: rtx4090
                - model: "4090"
  placement:
    akash:
      pricing:
        trainer:
          denom: uact
          amount: {PRICE_UACT}
deployment:
  trainer:
    akash:
      profile: trainer
      count: 1
"""


def deployment_closed(view: dict | str) -> bool:
    if not isinstance(view, dict):
        return False
    data = view.get("data") if isinstance(view.get("data"), dict) else view
    if not isinstance(data, dict):
        return False
    deployment = data.get("deployment") or {}
    return str(deployment.get("state") or "") == "closed"


def close_deployment(dseq: str) -> bool:
    last = ""
    for _ in range(16):
        status, payload = request("DELETE", f"/v1/deployments/{dseq}")
        view_status, view = request("GET", f"/v1/deployments/{dseq}")
        last = json.dumps(scrub({"delete": status, "get": view_status, "state": (view.get("data") or {}).get("deployment", {}).get("state") if isinstance(view, dict) else None}))
        log(f"close {dseq} {last}")
        if view_status == 200 and isinstance(view, dict) and deployment_closed(view):
            ACTIVE.pop(dseq, None)
            return True
        time.sleep(5)
    log(f"close failed {dseq} {last}")
    return False


def bid_rows(payload: dict | str) -> list[dict]:
    if not isinstance(payload, dict):
        return []
    data = payload.get("data")
    if isinstance(data, list):
        return [row for row in data if isinstance(row, dict)]
    return []


def bid_price(row: dict) -> tuple[str, str]:
    price = ((row.get("bid") or {}).get("price") or {})
    return str(price.get("denom") or ""), str(price.get("amount") or "")


def bid_cpu(row: dict) -> int:
    offers = (row.get("bid") or {}).get("resources_offer") or []
    for offer in offers:
        units = (((offer.get("resources") or {}).get("cpu") or {}).get("units") or {}).get("val")
        if units is not None:
            return int(Decimal(str(units)))
    return 0


def bid_gpu_ok(row: dict) -> bool:
    return "4090" in json.dumps((row.get("bid") or {}).get("resources_offer") or []).lower()


def acceptable_bid(row: dict) -> bool:
    if str((row.get("bid") or {}).get("state") or "open") not in ("open", "active"):
        return False
    denom, amount = bid_price(row)
    if not amount or not price_under_ceiling(denom, amount):
        return False
    return bid_gpu_ok(row)


def create_deployment(pubkey: str, cpu_units: int, hours: int) -> str:
    status, payload = request(
        "POST",
        "/v1/deployments",
        {"data": {"sdl": sdl_text(pubkey, cpu_units), "runtimeLimitHours": int(hours)}},
    )
    if status not in (200, 201) or not isinstance(payload, dict):
        raise RuntimeError(f"create failed {status} {json.dumps(scrub(payload))[:400]}")
    dseq = str((payload.get("data") or {}).get("dseq") or "")
    if not dseq:
        raise RuntimeError(f"create missing dseq {json.dumps(scrub(payload))[:400]}")
    ACTIVE[dseq] = "open"
    log(f"created dseq {dseq} cpu {cpu_units} hours {hours}")
    return dseq


def wait_bid(dseq: str, seconds: int) -> dict | None:
    deadline = time.time() + seconds
    while time.time() < deadline:
        status, payload = request("GET", f"/v1/bids?dseq={dseq}")
        rows = [row for row in bid_rows(payload) if acceptable_bid(row)]
        if rows:
            chosen = min(rows, key=lambda row: Decimal(bid_price(row)[1]))
            denom, amount = bid_price(chosen)
            log(
                f"bid dseq {dseq} cpu_milli {bid_cpu(chosen)} hourly {hourly_of(amount)} status {status}"
            )
            return chosen
        time.sleep(5)
    log(f"no acceptable bid for {dseq}")
    return None


def hourly_of(amount: str) -> str:
    return str(budget.hourly_usd(Decimal(amount)).quantize(Decimal("0.0001")))


def accept_bid(row: dict) -> None:
    ident = (row.get("bid") or {}).get("id") or {}
    body = {
        "leases": [
            {
                "dseq": str(ident.get("dseq")),
                "gseq": int(ident.get("gseq")),
                "oseq": int(ident.get("oseq")),
                "provider": ident.get("provider"),
            }
        ]
    }
    last_status = 0
    last_payload: dict | str = {}
    for attempt in range(4):
        status, payload = request("POST", "/v1/leases", body)
        last_status, last_payload = status, payload
        if status in (200, 201):
            log(f"accepted provider {ident.get('provider')} dseq {ident.get('dseq')}")
            return
        view_status, view = request("GET", f"/v1/deployments/{body['leases'][0]['dseq']}")
        leases = ((view.get("data") or {}).get("leases") or []) if isinstance(view, dict) else []
        if any(item.get("state") == "active" for item in leases):
            log(f"accepted provider {ident.get('provider')} dseq {ident.get('dseq')} after status {status}")
            return
        if status not in (429, 502, 503, 504):
            break
        log(f"accept status {status} attempt {attempt + 1} readback {view_status}")
        time.sleep(2 ** attempt)
    raise RuntimeError(f"accept failed {last_status} {json.dumps(scrub(last_payload))[:400]}")


def find_uri(obj) -> str | None:
    if isinstance(obj, dict):
        for name in ("hostUri", "host_uri", "hostURI"):
            value = obj.get(name)
            if isinstance(value, str) and value.startswith("http"):
                return value
        for value in obj.values():
            found = find_uri(value)
            if found:
                return found
    elif isinstance(obj, list):
        for value in obj:
            found = find_uri(value)
            if found:
                return found
    return None


def pick_endpoint(candidates: list[tuple[str, int]]) -> tuple[str, int] | None:
    public = [item for item in candidates if item[1] != 22]
    return (public or candidates or [None])[0]


def forwarded_endpoint(view: dict) -> tuple[str, int] | None:
    data = view.get("data") if isinstance(view.get("data"), dict) else {}
    candidates: list[tuple[str, int]] = []
    for lease in data.get("leases") or []:
        ports = ((lease.get("status") or {}).get("forwarded_ports") or {})
        for items in ports.values() if isinstance(ports, dict) else []:
            for item in items or []:
                host = item.get("host")
                external = item.get("externalPort")
                if host and external:
                    candidates.append((str(host), int(external)))
    return pick_endpoint(candidates)


def uri_for_owner(payload, provider: str) -> str:
    rows = payload
    if isinstance(payload, dict):
        rows = payload.get("data") or payload.get("providers") or []
    if isinstance(rows, dict):
        rows = [rows]
    if not isinstance(rows, list):
        return ""
    for row in rows:
        if not isinstance(row, dict):
            continue
        owner = str(row.get("owner") or row.get("address") or ((row.get("id") or {}).get("owner") if isinstance(row.get("id"), dict) else "") or "")
        if owner == provider:
            return find_uri(row) or ""
    return ""


def host_for_provider(provider: str) -> str:
    status, view = request("GET", f"/v1/providers/{provider}")
    if status == 200:
        found = find_uri(view) or uri_for_owner(view, provider)
        if found:
            return found
    status, view = request("GET", "/v1/providers", timeout=180)
    if status == 200:
        found = uri_for_owner(view, provider)
        if found:
            return found
    cache = Path("/tmp/loopear-gpu/providers.json")
    if cache.exists():
        try:
            return uri_for_owner(json.loads(cache.read_text(encoding="utf-8")), provider)
        except (OSError, json.JSONDecodeError):
            return ""
    return ""


def provider_status(host_uri: str, dseq: str, gseq: int, oseq: int, token: str) -> dict | None:
    base = host_uri.rstrip("/")
    if base.startswith("https://"):
        url = f"{base}/lease/{dseq}/{gseq}/{oseq}/status"
    else:
        url = f"https://{base}/lease/{dseq}/{gseq}/{oseq}/status"
    req = urllib.request.Request(url, headers={"Authorization": f"Bearer {token}", "Accept": "application/json", "User-Agent": UA})
    try:
        with urllib.request.urlopen(req, timeout=30, context=ssl._create_unverified_context()) as resp:
            return json.loads(resp.read().decode())
    except Exception as exc:
        log(f"provider status failed {type(exc).__name__}")
        return None


def endpoint_from_status(status: dict) -> tuple[str, int] | None:
    ports = status.get("forwarded_ports") or {}
    candidates: list[tuple[str, int]] = []
    if isinstance(ports, dict):
        groups = ports.values()
    else:
        groups = []
    for items in groups:
        for item in items or []:
            host = item.get("host")
            external = item.get("externalPort") or item.get("port")
            if host and external:
                candidates.append((str(host), int(external)))
    return pick_endpoint(candidates)


def wait_ssh_endpoint(dseq: str, provider: str, gseq: int, oseq: int) -> tuple[str, int]:
    token = ""
    host_uri = ""
    looked_up = False
    deadline = time.time() + 240
    while time.time() < deadline:
        status, view = request("GET", f"/v1/deployments/{dseq}")
        if status == 200 and isinstance(view, dict):
            found = forwarded_endpoint(view)
            if found:
                return found
        if not host_uri and not looked_up:
            looked_up = True
            host_uri = host_for_provider(provider)
            if host_uri:
                log(f"provider host {host_uri.split('://')[-1][:80]}")
        if host_uri and not token:
            jstatus, jwt = request(
                "POST",
                "/v1/create-jwt-token",
                {"data": {"ttl": 1800, "leases": {"access": "scoped", "scope": ["status"]}}},
            )
            if jstatus in (200, 201) and isinstance(jwt, dict):
                token = str((jwt.get("data") or {}).get("token") or "")
        if host_uri and token:
            remote = provider_status(host_uri, dseq, gseq, oseq, token)
            if isinstance(remote, dict):
                found = endpoint_from_status(remote)
                if found:
                    return found
        time.sleep(8)
    raise RuntimeError("ssh endpoint did not appear")


def ssh_base(host: str, port: int) -> list[str]:
    return [
        "ssh",
        "-i",
        str(STATE / "id_ed25519"),
        "-p",
        str(port),
        "-o",
        "StrictHostKeyChecking=accept-new",
        "-o",
        f"UserKnownHostsFile={STATE / 'known_hosts'}",
        "-o",
        "BatchMode=yes",
        "-o",
        "ConnectTimeout=15",
        "-o",
        "ServerAliveInterval=5",
        "-o",
        "ServerAliveCountMax=2",
        f"root@{host}",
    ]


def ssh(host: str, port: int, command: str, timeout: int = 60) -> subprocess.CompletedProcess:
    return subprocess.run(
        ["timeout", str(timeout), *ssh_base(host, port), command],
        check=False,
        capture_output=True,
    )


def ssh_text(host: str, port: int, command: str, timeout: int = 60) -> str:
    result = ssh(host, port, command, timeout)
    text = (result.stdout or b"").decode(errors="replace") + (result.stderr or b"").decode(errors="replace")
    if "ac.sk." in text:
        text = "redacted"
    return text


def ensure_key() -> str:
    STATE.mkdir(parents=True, exist_ok=True)
    private = STATE / "id_ed25519"
    public = STATE / "id_ed25519.pub"
    if not private.exists():
        subprocess.check_call(["ssh-keygen", "-t", "ed25519", "-N", "", "-f", str(private), "-C", "loopear-rerun"])
    return public.read_text(encoding="utf-8").strip()


def acquire(pubkey: str, hours: int) -> dict:
    for cpu in (4, 1):
        dseq = create_deployment(pubkey, cpu, hours)
        row = wait_bid(dseq, 120)
        if row is None:
            if not close_deployment(dseq):
                raise RuntimeError(f"could not close the empty order {dseq}")
            continue
        accept_bid(row)
        ident = row["bid"]["id"]
        denom, amount = bid_price(row)
        return {
            "dseq": dseq,
            "provider": ident["provider"],
            "gseq": int(ident["gseq"]),
            "oseq": int(ident["oseq"]),
            "cpu_milli": bid_cpu(row),
            "hourly_usd": hourly_of(amount),
            "denom": denom,
        }
    raise RuntimeError("no 4090 bid at or under $0.40/hr")


def sync_code(host: str, port: int) -> None:
    ssh(host, port, "mkdir -p /workspace/loopear", timeout=30)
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
            "__pycache__",
            "--exclude",
            "hf-cache",
            "-C",
            str(REPO),
            ".",
        ],
        stdout=subprocess.PIPE,
    )
    result = subprocess.run(
        ["timeout", "180", *ssh_base(host, port), "tar xzf - -C /workspace/loopear"],
        stdin=tar.stdout,
        check=False,
        capture_output=True,
    )
    if tar.stdout:
        tar.stdout.close()
    tar.wait()
    if result.returncode != 0:
        raise RuntimeError(f"code sync failed {result.stderr.decode(errors='replace')[:300]}")


def install_python(host: str, port: int) -> None:
    result = ssh(
        host,
        port,
        "export DEBIAN_FRONTEND=noninteractive; apt-get update -qq && apt-get install -y -qq libsndfile1 gcc g++ && /opt/conda/bin/pip install -q huggingface-hub==0.29.3 soundfile==0.13.1 safetensors==0.5.3 pyarrow scikit-learn==1.6.1 scipy && /opt/conda/bin/python -c 'import sklearn,soundfile,pyarrow'",
        timeout=600,
    )
    if result.returncode != 0:
        tail = ((result.stdout or b"") + (result.stderr or b""))[-400:].decode(errors="replace")
        raise RuntimeError(f"python deps failed {tail}")


def pull_tree(host: str, port: int, dest: Path) -> bool:
    dest.mkdir(parents=True, exist_ok=True)
    partial = dest / "latest.tar.gz.partial"
    try:
        with partial.open("wb") as handle:
            result = subprocess.run(
                ["timeout", "300", *ssh_base(host, port), "/opt/conda/bin/python -c 'import os,subprocess,pathlib; os.chdir(\"/workspace/loopear\"); files=[p for p in (\"results\",\"checkpoints\",\"run.log\") if pathlib.Path(p).exists()]; raise SystemExit(subprocess.call([\"tar\",\"czf\",\"-\",*files]))'"],
                check=False,
                stdout=handle,
                stderr=subprocess.PIPE,
            )
    except OSError as exc:
        log(f"copy write failed errno {exc.errno}")
        partial.unlink(missing_ok=True)
        return False
    if result.returncode != 0 or not partial.exists() or partial.stat().st_size == 0:
        log(f"copy failed rc {result.returncode}")
        partial.unlink(missing_ok=True)
        return False
    archive = dest / "latest.tar.gz"
    staging = dest / "box-staging"
    if staging.exists():
        shutil.rmtree(staging)
    staging.mkdir(parents=True)
    unpacked = subprocess.run(["tar", "xzf", str(partial), "-C", str(staging)], check=False, capture_output=True)
    if unpacked.returncode != 0:
        log("copy extract failed")
        shutil.rmtree(staging, ignore_errors=True)
        partial.unlink(missing_ok=True)
        return False
    store_copy_tree(staging, dest / "box")
    shutil.rmtree(staging, ignore_errors=True)
    store_copy_file(partial, archive)
    partial.unlink(missing_ok=True)
    return True


def read_remote_heartbeat(dest: Path) -> dict:
    path = dest / "box" / "results" / "heartbeat.json"
    if not path.exists():
        return {}
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError:
        return {}


def append_heartbeat(dest: Path, dseq: str, beat: dict, copied: bool, last_copy: str) -> str:
    now = utc_now()
    if copied:
        last_copy = now
    row = {
        "copy_ok": copied,
        "dseq": dseq,
        "finite": beat.get("finite"),
        "last_successful_copy_utc": last_copy,
        "loss": beat.get("loss"),
        "name": beat.get("name"),
        "step": beat.get("step"),
        "utc": now,
    }
    try:
        dest.mkdir(parents=True, exist_ok=True)
        with (dest / "heartbeat.jsonl").open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(row, sort_keys=True) + "\n")
    except OSError as exc:
        log(f"heartbeat write failed errno {getattr(exc, 'errno', None)}")
    return last_copy


def sha256_file(path: Path) -> str:
    import hashlib

    digest = hashlib.sha256()
    digest.update(path.read_bytes())
    return digest.hexdigest()


def record(checks: list[dict], name: str, ok: bool, detail: dict | None = None) -> None:
    checks.append({"detail": detail or {}, "name": name, "ok": bool(ok)})
    log(f"check {name} ok={ok}")


def write_smoke(checks: list[dict]) -> None:
    SMOKE_DIR.mkdir(parents=True, exist_ok=True)
    payload = {"checks": checks, "ok": smoke_record_ok({"ok": True, "checks": checks}) if len(checks) == len(SMOKE_CHECKS) and all(item["ok"] for item in checks) else False}
    if not all(item.get("ok") for item in checks) or [item["name"] for item in checks] != list(SMOKE_CHECKS):
        payload["ok"] = False
    (SMOKE_DIR / "smoke.json").write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def run_smoke() -> bool:
    checks: list[dict] = []
    lease = None
    try:
        pubkey = ensure_key()
        lease = acquire(pubkey, 1)
        record(checks, "lease_4090_under_40_cents", True, {k: lease[k] for k in ("dseq", "cpu_milli", "hourly_usd", "provider")})
        host, port = wait_ssh_endpoint(lease["dseq"], lease["provider"], lease["gseq"], lease["oseq"])
        lease["host"] = host
        lease["port"] = port
        ready = ""
        for _ in range(24):
            ready = ssh_text(host, port, "test -f /workspace/ssh-ready && echo READY", 20)
            if "READY" in ready:
                break
            time.sleep(10)
        record(checks, "ssh_up", "READY" in ready, {"host": host, "port": port})
        if "READY" not in ready:
            return False
        gpu = ssh_text(host, port, "nvidia-smi --query-gpu=name --format=csv,noheader", 30)
        record(checks, "nvidia_smi_rtx_4090", "RTX 4090" in gpu, {"name": gpu.strip()[:120]})
        if "RTX 4090" not in gpu:
            return False
        install_python(host, port)
        sync_code(host, port)
        ran = ssh(
            host,
            port,
            f"cd /workspace/loopear && LOOPEAR_SMOKE=1 LOOPEAR_DSEQ={lease['dseq']} PYTHONPATH=/workspace/loopear OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 /opt/conda/bin/python -u scripts/overnight_4090.py",
            timeout=600,
        )
        smoke_log = (ran.stdout or b"").decode(errors="replace") + (ran.stderr or b"").decode(errors="replace")
        (SMOKE_DIR / "smoke-remote.log").write_text(smoke_log, encoding="utf-8")
        remote_log = ssh_text(host, port, "cat /workspace/loopear/results/smoke.log", 20)
        attention_ok = "smoke_attention step 1" in remote_log and "finite True" in remote_log.split("smoke_slot")[0]
        slot_part = remote_log.split("smoke_slot step 1", 1)
        slot_ok = len(slot_part) == 2 and "finite True" in slot_part[1]
        record(checks, "attention_step_finite", attention_ok)
        if not attention_ok:
            return False
        record(checks, "slot_step_finite", slot_ok)
        if not slot_ok:
            return False
        listing = ssh_text(
            host,
            port,
            "sha256sum /workspace/loopear/checkpoints/smoke_attention_step1.pt /workspace/loopear/checkpoints/smoke_slot_step1.pt; test -s /workspace/loopear/results/smoke.log && echo LOG_OK",
            30,
        )
        on_box = "LOG_OK" in listing and listing.count("smoke_") >= 2
        record(checks, "checkpoint_and_log_on_box", on_box, {"listing": listing.strip()[:500]})
        if not on_box:
            return False
        copied = pull_tree(host, port, SMOKE_DIR)
        local_ok = copied
        if copied:
            for name in ("smoke_attention_step1.pt", "smoke_slot_step1.pt"):
                local = SMOKE_DIR / "box" / "checkpoints" / name
                remote_line = [line for line in listing.splitlines() if line.endswith(name)]
                local_ok = local_ok and local.exists() and bool(remote_line) and remote_line[0].split()[0] == sha256_file(local)
            log_file = SMOKE_DIR / "box" / "results" / "smoke.log"
            local_ok = local_ok and log_file.exists() and "finite True" in log_file.read_text(encoding="utf-8")
        record(checks, "copied_to_store", local_ok)
        if not local_ok:
            return False
        closed = close_deployment(lease["dseq"])
        view_status, view = request("GET", f"/v1/deployments/{lease['dseq']}")
        readback = view_status == 200 and isinstance(view, dict) and deployment_closed(view) and closed
        record(checks, "lease_closed_readback", readback, {"state": (view.get("data") or {}).get("deployment", {}).get("state") if isinstance(view, dict) else None})
        return readback
    except Exception as exc:
        log(f"smoke error {type(exc).__name__}: {exc}")
        if len(checks) < len(SMOKE_CHECKS):
            record(checks, SMOKE_CHECKS[len(checks)], False, {"error": str(exc)[:300]})
        return False
    finally:
        write_smoke(checks)
        for dseq in list(ACTIVE):
            close_deployment(dseq)


def launch_trainer(host: str, port: int, dseq: str, steps: int, extra: dict[str, str]) -> None:
    payload = {
        "CC": "gcc",
        "CXX": "g++",
        "HF_HUB_CACHE": "/workspace/loopear/hf-cache",
        "LOOPEAR_DSEQ": str(dseq),
        "LOOPEAR_SAVE_EVERY": str(SAVE_EVERY),
        "LOOPEAR_STEPS": str(steps),
        "MKL_NUM_THREADS": "1",
        "OMP_NUM_THREADS": "1",
        "PYTHONPATH": "/workspace/loopear",
    }
    payload.update({key: str(value) for key, value in extra.items()})
    command = (
        "/opt/conda/bin/python - << 'PY'\n"
        "import json, os, subprocess\n"
        "from pathlib import Path\n"
        "env = os.environ.copy()\n"
        f"env.update(json.loads({json.dumps(json.dumps(payload))}))\n"
        "log = open('/workspace/loopear/run.log', 'ab', buffering=0)\n"
        "proc = subprocess.Popen(['/opt/conda/bin/python', '-u', 'scripts/overnight_4090.py'], cwd='/workspace/loopear', env=env, stdout=log, stderr=subprocess.STDOUT, start_new_session=True)\n"
        "Path('/workspace/loopear/train.pid').write_text(str(proc.pid))\n"
        "print(proc.pid)\n"
        "PY"
    )
    text = ssh_text(host, port, command, 30)
    log(f"trainer launch {text.strip()[:200]}")
    time.sleep(2)
    alive = ssh_text(host, port, "test -s /workspace/loopear/train.pid && kill -0 $(cat /workspace/loopear/train.pid) && echo ALIVE", 20)
    if "ALIVE" not in alive:
        raise RuntimeError(f"trainer did not stay up {alive[:200]}")


def push_files(host: str, port: int, source: Path, names: list[str]) -> None:
    missing = [name for name in names if not (source / name).exists()]
    if missing:
        raise RuntimeError(f"preload missing {missing[:4]}")
    ssh(host, port, "mkdir -p /workspace/loopear/checkpoints /workspace/loopear/results", timeout=30)
    tar = subprocess.Popen(["tar", "czf", "-", "-C", str(source), *names], stdout=subprocess.PIPE)
    result = subprocess.run(
        ["timeout", "180", *ssh_base(host, port), "tar xzf - -C /workspace/loopear"],
        stdin=tar.stdout,
        check=False,
        capture_output=True,
    )
    if tar.stdout:
        tar.stdout.close()
    tar.wait()
    if result.returncode != 0:
        raise RuntimeError(f"preload failed {result.stderr.decode(errors='replace')[:300]}")


def store_copy_file(source: Path, dest: Path) -> None:
    last: OSError | None = None
    for attempt in range(8):
        try:
            dest.parent.mkdir(parents=True, exist_ok=True)
            with source.open("rb") as inp, dest.open("wb") as out:
                while True:
                    chunk = inp.read(1024 * 1024)
                    if not chunk:
                        break
                    out.write(chunk)
            return
        except OSError as exc:
            last = exc
            time.sleep(min(2 ** attempt, 16))
    if last is not None:
        raise last


def store_copy_tree(source: Path, dest: Path) -> None:
    if dest.exists():
        shutil.rmtree(dest)
    dest.mkdir(parents=True)
    for item in source.rglob("*"):
        target = dest / item.relative_to(source)
        if item.is_dir():
            target.mkdir(parents=True, exist_ok=True)
        elif item.is_file():
            store_copy_file(item, target)


def preserve_partial() -> Path:
    needed = PARTIAL_BOX / "checkpoints" / "run1_ctrl_256_step1000.pt"
    if not needed.exists():
        raise SystemExit("saved run 1 checkpoint is missing; completion not started")
    return PARTIAL_BOX


def jsonl_by_step(path: Path) -> dict[int, dict]:
    rows: dict[int, dict] = {}
    if not path.exists():
        return rows
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        rows[int(row["step"])] = row
    return rows


def cell(value) -> str:
    if value is None:
        return "—"
    if isinstance(value, float):
        return f"{value:.4f}"
    return str(value)


def write_1000_table(box: Path, lease: dict) -> bool:
    scores_path = box / "results" / "scores.json"
    scores = json.loads(scores_path.read_text(encoding="utf-8")) if scores_path.exists() else {"runs": [], "unavailable": {}}
    by_name = {row.get("name"): row for row in scores.get("runs") or []}
    lines = [
        "# Four matched 1,000-step runs",
        "",
        "Runs 1–3 finished on dseq `1795967273494` (1 CPU, $0.3475/hr, RTX 4090). That lease was already closed. Its run 4 copy stops at step 807, with a step-800 checkpoint. The run 4 row is a new 1,000-step training on dseq `"
        + str(lease.get("dseq"))
        + "` at the same batch 256, seed 42, 4.0 s crops, bf16, and learning rate 3e-4. The DataLoader returns waveforms, and the mel is computed once per batch on CUDA.",
        "",
        "| Run | Step 50 loss | Step 1000 loss | Finite through 1,000 | Off-diag cosine | Scramble gap | Silent norm | Mean slot cosine |",
        "| --- | ---: | ---: | --- | ---: | ---: | ---: | ---: |",
    ]
    all_finite = True
    for name in RUN_NAMES:
        rows = jsonl_by_step(box / "results" / f"{name}.jsonl")
        step50 = rows.get(49)
        final = rows.get(999)
        finite = (
            len(rows) >= 1000
            and step50 is not None
            and final is not None
            and all(int(row.get("finite", 0)) == 1 for row in rows.values())
        )
        all_finite = all_finite and finite
        score = by_name.get(name) or {}
        lines.append(
            "| {name} | {s50} | {s1000} | {finite} | {off} | {gap} | {silent} | {slot} |".format(
                name=name,
                s50=cell(None if step50 is None else step50.get("loss")),
                s1000=cell(None if final is None else final.get("loss")),
                finite="yes" if finite else "no",
                off=cell(score.get("offdiag_cosine")),
                gap=cell(score.get("scramble_gap")),
                silent=cell(score.get("silent_norm")),
                slot=cell(score.get("mean_slot_cosine")),
            )
        )
    unavailable = scores.get("unavailable") or {}
    lines.extend(["", "These scores are not on the box:"])
    for key, reason in unavailable.items():
        lines.append(f"- {key}: {reason}")
    lines.append("")
    lines.append(f"Completion lease `{lease.get('dseq')}` at ${lease.get('hourly_usd')}/hr, cpu_milli {lease.get('cpu_milli')}.")
    lines.append("")
    TABLE_PATH.parent.mkdir(parents=True, exist_ok=True)
    TABLE_PATH.write_text("\n".join(lines), encoding="utf-8")
    log(f"wrote {TABLE_PATH} finite={all_finite}")
    return all_finite and scores_path.exists() and (box / "results" / "train_done.json").exists()


def remote_names(host: str, port: int, directory: str) -> list[str]:
    text = ssh_text(host, port, f"ls -1 {directory} 2>/dev/null || true", 30)
    names = []
    for line in text.splitlines():
        name = line.strip().split("/")[-1]
        if not name or " " in name or name.startswith("bash"):
            continue
        names.append(name)
    return names


def pull_named(host: str, port: int, directory: str, name: str, dest: Path) -> bool:
    if not name or "/" in name or name.startswith("."):
        return False
    try:
        if dest.exists() and dest.stat().st_size > 1_000_000 and name.endswith(".pt"):
            return True
        dest.parent.mkdir(parents=True, exist_ok=True)
    except OSError as exc:
        log(f"store prepare failed {name} errno {getattr(exc, 'errno', None)}")
        return False
    scratch = STATE / "pulls"
    scratch.mkdir(parents=True, exist_ok=True)
    partial = scratch / f"{name}.partial"
    try:
        with partial.open("wb") as handle:
            result = subprocess.run(
                ["timeout", "120", *ssh_base(host, port), f"tar czf - -C {directory} {name}"],
                check=False,
                stdout=handle,
                stderr=subprocess.PIPE,
            )
    except OSError as exc:
        log(f"checkpoint write failed {name} errno {exc.errno}")
        partial.unlink(missing_ok=True)
        return False
    if result.returncode != 0 or not partial.exists() or partial.stat().st_size == 0:
        partial.unlink(missing_ok=True)
        return False
    staging = scratch / f"unpack-{name}"
    if staging.exists():
        shutil.rmtree(staging, ignore_errors=True)
    staging.mkdir(parents=True)
    unpacked = subprocess.run(["tar", "xzf", str(partial), "-C", str(staging)], check=False, capture_output=True)
    got = staging / name
    if unpacked.returncode != 0 or not got.exists() or got.stat().st_size == 0:
        shutil.rmtree(staging, ignore_errors=True)
        partial.unlink(missing_ok=True)
        return False
    try:
        store_copy_file(got, dest)
    except OSError as exc:
        log(f"store copy failed {name} errno {getattr(exc, 'errno', None)}")
        shutil.rmtree(staging, ignore_errors=True)
        partial.unlink(missing_ok=True)
        return False
    shutil.rmtree(staging, ignore_errors=True)
    partial.unlink(missing_ok=True)
    log(f"stored {dest.name} {dest.stat().st_size}")
    return True


SEEN_SIZES: dict[str, int] = {}


def stable_checkpoints(host: str, port: int) -> list[str]:
    text = ssh_text(host, port, "stat -c '%n %s' /workspace/loopear/checkpoints/*.pt 2>/dev/null || true", 30)
    ready = []
    for line in text.splitlines():
        parts = line.strip().split()
        if len(parts) != 2 or not parts[0].endswith(".pt"):
            continue
        name = parts[0].rsplit("/", 1)[-1]
        try:
            size = int(parts[1])
        except ValueError:
            continue
        if SEEN_SIZES.get(name) == size and size > 1_000_000:
            ready.append(name)
        SEEN_SIZES[name] = size
    return ready


def wanted_result(name: str) -> bool:
    if name in {"heartbeat.json", "heartbeat.jsonl", "plan.json", "train_done.json"}:
        return True
    return name.startswith("run") and (name.endswith(".jsonl") or name.endswith(".json"))


def pull_scale_progress(host: str, port: int) -> int:
    fresh = 0
    for name in stable_checkpoints(host, port):
        dest = SCALE_CHECKPOINTS / name
        try:
            if dest.exists() and dest.stat().st_size > 1_000_000:
                continue
        except OSError:
            pass
        if pull_named(host, port, "/workspace/loopear/checkpoints", name, dest):
            fresh += 1
    try:
        names = remote_names(host, port, "/workspace/loopear/results")
    except OSError:
        names = []
    for name in names:
        if not wanted_result(name):
            continue
        pull_named(host, port, "/workspace/loopear/results", name, SCALE_DIR / "results" / name)
    pull_named(host, port, "/workspace/loopear", "run.log", SCALE_DIR / "run.log")
    return fresh


def finals_ready() -> bool:
    try:
        return all((SCALE_CHECKPOINTS / name).exists() and (SCALE_CHECKPOINTS / name).stat().st_size > 1_000_000 for name in FINAL_CHECKPOINTS)
    except OSError:
        return False


def step50_nonfinite() -> str:
    for name in RUN_NAMES:
        path = SCALE_DIR / "results" / f"{name}_step50.json"
        try:
            if not path.exists():
                continue
            row = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            continue
        if row.get("finite") is False:
            return name
    log_path = SCALE_DIR / "run.log"
    try:
        text = log_path.read_text(encoding="utf-8", errors="replace")
    except OSError:
        return ""
    if '"reason": "step 50 is non-finite"' in text:
        return "run.log"
    return ""


def run_leased(
    dest: Path,
    hours: int,
    deadline_s: int,
    steps: int,
    extra: dict[str, str],
    preload: list[str] | None,
    make_table: bool,
    watch_checkpoints: bool = False,
    preload_root: Path | None = None,
) -> bool:
    if dest not in EXTRA_LOGS:
        EXTRA_LOGS.append(dest)
    pubkey = ensure_key()
    lease = None
    finished = False
    should_close = False
    try:
        lease = acquire(pubkey, hours)
        host, port = wait_ssh_endpoint(lease["dseq"], lease["provider"], lease["gseq"], lease["oseq"])
        deadline = time.time() + deadline_s
        log(f"lease {lease['dseq']} cpu_milli {lease['cpu_milli']} hourly {lease['hourly_usd']} steps {steps} deadline_in_s {int(deadline - time.time())}")
        ready = False
        for _ in range(30):
            if "READY" in ssh_text(host, port, "test -f /workspace/ssh-ready && echo READY", 20):
                ready = True
                break
            time.sleep(10)
        if not ready:
            raise RuntimeError("ssh never became ready")
        gpu = ssh_text(host, port, "nvidia-smi --query-gpu=name --format=csv,noheader", 30)
        if "RTX 4090" not in gpu:
            raise RuntimeError(f"gpu is {gpu.strip()[:120]}")
        install_python(host, port)
        sync_code(host, port)
        if preload:
            push_files(host, port, preload_root or PARTIAL_BOX, preload)
        launch_trainer(host, port, lease["dseq"], steps, extra)
        global TRAINING
        TRAINING = True
        last_copy = ""
        while True:
            if not watch_checkpoints and time.time() >= deadline:
                log("wall clock reached; copying before close")
                pull_tree(host, port, dest)
                append_heartbeat(dest, lease["dseq"], read_remote_heartbeat(dest), True, last_copy)
                should_close = True
                break
            beat = {}
            copied = False
            try:
                if watch_checkpoints:
                    fresh = pull_scale_progress(host, port)
                    heart = SCALE_DIR / "results" / "heartbeat.json"
                    if heart.exists():
                        try:
                            beat = json.loads(heart.read_text(encoding="utf-8"))
                        except json.JSONDecodeError:
                            beat = {}
                    copied = fresh >= 0
                    done = finals_ready()
                else:
                    copied = pull_tree(host, port, dest)
                    beat = read_remote_heartbeat(dest)
                    done = (dest / "box" / "results" / "scores.json").exists() and (dest / "box" / "results" / "train_done.json").exists()
            except OSError as exc:
                log(f"copy failed errno {getattr(exc, 'errno', None)}; lease stays up")
                time.sleep(10)
                continue
            last_copy = append_heartbeat(dest, lease["dseq"], beat, copied, last_copy)
            status = ssh_text(
                host,
                port,
                "stat=$(ps -p $(cat /workspace/loopear/train.pid) -o stat= 2>/dev/null || echo GONE); case $stat in Z*|GONE) echo DEAD;; *) echo ALIVE;; esac",
                20,
            )
            if "ALIVE" in status:
                alive = "yes"
            elif "DEAD" in status:
                alive = "no"
            else:
                alive = "unknown"
            failed = step50_nonfinite() if watch_checkpoints else ""
            log(f"step {beat.get('step')} name {beat.get('name')} copy {copied} alive {alive} finals {finals_ready() if watch_checkpoints else ''} step50 {failed}")
            if watch_checkpoints:
                if done:
                    try:
                        pull_scale_progress(host, port)
                    except OSError as exc:
                        log(f"copy failed errno {getattr(exc, 'errno', None)}; lease stays up")
                        time.sleep(10)
                        continue
                    finished = finals_ready()
                    if finished:
                        should_close = True
                        break
                elif failed:
                    try:
                        pull_scale_progress(host, port)
                    except OSError as exc:
                        log(f"copy failed errno {getattr(exc, 'errno', None)}; closing after step 50")
                    should_close = True
                    log(f"step 50 is non-finite for {failed}; closing the lease")
                    break
                elif alive == "no":
                    log("trainer is not running; lease stays up")
                time.sleep(20)
                continue
            if done or alive == "no":
                pull_tree(host, port, dest)
                append_heartbeat(dest, lease["dseq"], read_remote_heartbeat(dest), True, last_copy)
                finished = done
                should_close = True
                break
            time.sleep(120)
        if make_table:
            finished = write_1000_table(dest / "box", lease)
    finally:
        if lease and (should_close or not TRAINING):
            close_deployment(lease["dseq"])
            view_status, view = request("GET", f"/v1/deployments/{lease['dseq']}")
            state = (view.get("data") or {}).get("deployment", {}).get("state") if isinstance(view, dict) else None
            log(f"readback {view_status} {state}")
            try:
                dest.mkdir(parents=True, exist_ok=True)
                (dest / "lease.json").write_text(
                    json.dumps(
                        {
                            "cpu_milli": lease["cpu_milli"],
                            "dseq": lease["dseq"],
                            "hourly_usd": lease["hourly_usd"],
                            "readback_state": state,
                            "steps": steps,
                        },
                        indent=2,
                    )
                    + "\n",
                    encoding="utf-8",
                )
            except OSError as exc:
                log(f"lease record failed errno {getattr(exc, 'errno', None)}")
            if state != "closed":
                finished = False
        elif lease:
            log(f"leaving dseq {lease['dseq']} open")
    return finished


def run_finish() -> bool:
    smoke_path = SMOKE_DIR / "smoke.json"
    if not smoke_path.exists() or not smoke_record_ok(json.loads(smoke_path.read_text(encoding="utf-8"))):
        raise SystemExit("smoke file is not a pass; completion not started")
    preserve_partial()
    preload = [
        "checkpoints/run1_ctrl_256_step1000.pt",
        "checkpoints/run2_slot_warm_step1000.pt",
        "checkpoints/run3_slot_bg_step1000.pt",
        "results/run1_ctrl_256.jsonl",
        "results/run2_slot_warm.jsonl",
        "results/run3_slot_bg.jsonl",
        "results/run1_ctrl_256_step50.json",
        "results/run2_slot_warm_step50.json",
        "results/run3_slot_bg_step50.json",
        "results/run1_step50_ready.json",
    ]
    return run_leased(
        STORE / "internal" / "akash-1000",
        2,
        90 * 60,
        1000,
        {"LOOPEAR_BATCH": "256", "LOOPEAR_COMPILE": "0", "LOOPEAR_LR": "0.0003", "LOOPEAR_WORKERS": "0"},
        preload,
        True,
    )


def run_scale() -> bool:
    return run_leased(
        SCALE_DIR,
        12,
        (11 * 60 + 30) * 60,
        5000,
        {
            "LOOPEAR_BATCH": "256",
            "LOOPEAR_COMPILE": "1",
            "LOOPEAR_LR": "0.0006",
            "LOOPEAR_RESUME_NAME": "run1_ctrl_256",
            "LOOPEAR_RESUME_STEP": "3400",
            "LOOPEAR_SKIP_BOX_EVAL": "1",
            "LOOPEAR_WORKERS": "0",
        },
        [
            "checkpoints/run1_ctrl_256_step3400.pt",
            "results/run1_ctrl_256.jsonl",
            "results/run1_ctrl_256_step50.json",
        ],
        False,
        True,
        SCALE_DIR,
    )


def _close_active() -> None:
    if TRAINING:
        log("guard exit during training; leaving the lease up")
        return
    for dseq in list(ACTIVE):
        try:
            close_deployment(dseq)
        except Exception as exc:
            log(f"exit close failed {type(exc).__name__}")


def _on_signal(signum, _frame) -> None:
    log(f"signal {signum}; closing the open lease")
    _close_active()
    raise SystemExit(128 + int(signum))


def main() -> None:
    signal.signal(signal.SIGTERM, _on_signal)
    signal.signal(signal.SIGINT, _on_signal)
    import atexit
    atexit.register(_close_active)
    os.chdir(REPO)
    if "--scale-5000" not in sys.argv:
        raise SystemExit("pass --scale-5000 to train the four 5000-step runs")
    if not run_scale():
        log("5000-step checkpoints were not all stored")
        raise SystemExit(1)


if __name__ == "__main__":
    main()
