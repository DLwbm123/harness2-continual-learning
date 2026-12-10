"""Start and stop our own loopback model service around one invocation."""
import fcntl
import json
from datetime import datetime, timezone
import os
import signal
import socket
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

ROOT = Path.cwd()
PORT = 18741


def stop(proc):
    try:
        os.killpg(proc.pid, signal.SIGTERM)
    except ProcessLookupError:
        return
    until = time.monotonic() + 15
    while time.monotonic() < until:
        proc.poll()
        try:
            os.killpg(proc.pid, 0)
        except ProcessLookupError:
            return
        time.sleep(0.2)
    try:
        os.killpg(proc.pid, signal.SIGKILL)
    except ProcessLookupError:
        pass
    proc.wait()


def main():
    if sys.argv[1:] not in (["run"], ["check"]):
        sys.exit("Choose check or run")
    mode = sys.argv[1]
    lock = open("state/control.lock", "a")
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    with socket.socket() as sock:
        sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        sock.bind(("127.0.0.1", PORT))
    gpu_rows = subprocess.check_output(
        ["nvidia-smi", "--query-gpu=index,uuid,memory.free", "--format=csv,noheader,nounits"],
        text=True).splitlines()
    candidates = [(int(index), uuid.strip(), int(free)) for index, uuid, free in
                  (row.split(",") for row in gpu_rows)]
    wanted = os.environ.get("GPU_INDEX")
    device = next(((i, uuid) for i, uuid, free in candidates if free >= 64000 and
                (wanted is None or i == int(wanted))), None)
    if device is None:
        sys.exit("No eligible GPU has 64000 MiB free")
    os.environ["CUDA_DEVICE_ORDER"] = "PCI_BUS_ID"
    gpu, device_uuid = device
    os.environ["CUDA_VISIBLE_DEVICES"] = str(gpu)
    cutoff = datetime(2026,12,11,2,47,tzinfo=timezone.utc).timestamp()
    # Reserve 45 seconds for child-process cleanup, including after any resume.
    deadline = time.monotonic() + cutoff - time.time() - 45
    next_sample = 0
    mount_device = Path("/data").stat().st_dev
    baseline = json.loads(Path("trial03/resources.json").read_text())["baseline_bytes"]
    next_disk_check = 0

    def guard():
        nonlocal next_disk_check, next_sample
        if time.monotonic() >= deadline:
            raise TimeoutError("Run time limit reached")
        if time.monotonic() >= next_disk_check:
            used = int(subprocess.check_output(["du", "-s", "-B1", "."], text=True).split()[0])
            fs = os.statvfs(".")
            free = fs.f_bavail * fs.f_frsize
            health = {"utc":datetime.now(timezone.utc).isoformat(),"free_bytes":free,"project_bytes":used,
                      "growth_bytes":used-baseline}
            if time.monotonic() >= next_sample:
                with open("trial03/storage.jsonl", "a") as sample:
                    sample.write(json.dumps(health)+"\n")
                next_sample = time.monotonic() + 1800
            if Path(".").stat().st_dev != mount_device or free < 250_000_000_000:
                raise RuntimeError(f"Data mount or free-space reserve violated: {health}")
            if used >= 44_000_000_000 or used-baseline >= 40_000_000_000:
                raise RuntimeError("Project disk guard reached 44 GB")
            next_disk_check = time.monotonic() + 15

    guard()
    if any((ROOT / "weights").glob("*.part")):
        sys.exit("Model download incomplete")
    log = open("trial03/service.log", "w", buffering=1)
    signal.signal(signal.SIGTERM, lambda *_: sys.exit(143))
    server = subprocess.Popen(["python", "service.py"], stdout=log,
                              stderr=subprocess.STDOUT, start_new_session=True)
    job = None
    try:
        for _ in range(450):
            guard()
            if server.poll() is not None:
                raise RuntimeError("Server exited; see trial03/service.log")
            try:
                with urllib.request.urlopen(f"http://127.0.0.1:{PORT}/v1/models", timeout=3) as r:
                    if any(m["id"] == "worker" for m in json.load(r)["data"]):
                        break
            except OSError:
                pass
            time.sleep(2)
        else:
            raise TimeoutError("Model server readiness timed out")
        print(f"Model ready on GPU {gpu}", flush=True)
        job = subprocess.Popen(["python", "trial03/run.py", "trial03/out"], start_new_session=True)
        while job.poll() is None:
            guard()
            if server.poll() is not None:
                raise RuntimeError("Model server stopped during the job")
            time.sleep(2)
        return job.returncode
    finally:
        if job is not None:
            stop(job)
        stop(server)
        log.close()


if __name__ == "__main__":
    sys.exit(main())

