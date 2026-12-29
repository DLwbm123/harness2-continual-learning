"""Private, single-worker time and disk supervisor. Linux. Run in the trial directory."""
import csv
import fcntl
import json
import os
from pathlib import Path
import shutil
import signal
import subprocess
import sys
import time

LIMIT = 25_000_000_000
RESERVE = 250_000_000_000
halt = False


def stop(*_):
    global halt
    halt = True


def append(name, record):
    with open(name, "a") as stream:
        print(json.dumps(record, allow_nan=False, ensure_ascii=True), file=stream)


def usage():
    # Default physical traversal excludes the targets of shared symlinks.
    for _ in range(3):
        r = subprocess.run(["du", "-s", "-B1", "."], capture_output=True, timeout=8)
        if r.returncode == 0:
            return int(r.stdout.split()[0]), shutil.disk_usage(".").free
        time.sleep(.3)  # A compiler scratch file may disappear mid-sample.
    raise RuntimeError("cannot measure local disk usage")


def process_rows(pid):
    # Include the supervisor and only its own worker session. Capture full argv.
    raw = subprocess.check_output(
        ["ps", "-ww", "-p", str(os.getpid()), "--sid", str(pid),
         "-o", "pid=,ppid=,pgid=,sid=,stat=,comm=,args="],
        text=True, errors="replace", timeout=4)
    rows = {}
    for line in raw.splitlines():
        row = line.split(None, 6)
        if len(row) >= 6 and (int(row[0]) == os.getpid() or int(row[3]) == pid):
            rows[int(row[0])] = row
    if os.getpid() not in rows:
        raise RuntimeError("missing supervisor identity")
    return rows


def gpu_rows(gpu, owners):
    raw = subprocess.check_output(
        ["nvidia-smi", "-i", gpu, "--query-compute-apps=pid,process_name,used_gpu_memory",
         "--format=csv,noheader,nounits"], text=True, errors="replace", timeout=8)
    result = {}
    for row in csv.reader(raw.splitlines(), skipinitialspace=True):
        if len(row) == 3 and row[0].isdigit() and int(row[0]) in owners:
            result[int(row[0])] = [row[1], int(row[2]) if row[2].isdigit() else None]
    return result


def status(proc):
    # Preserve the worker PID as our process-group identity until all cleanup
    # is finished. Never send signals using a stale PID from a previous run.
    event = os.waitid(os.P_PID, proc.pid, os.WEXITED | os.WNOHANG | os.WNOWAIT)
    if event is not None:
        return event.si_status if event.si_code == os.CLD_EXITED else 128 + event.si_status
    return None


def cleanup(proc):
    if proc is None:
        return
    # The direct child is unreaped and started a fresh session via setsid().
    # Only its process group is in scope, including any surviving workers.
    if os.getpgid(proc.pid) != proc.pid or os.getsid(proc.pid) != proc.pid:
        raise RuntimeError("worker process group changed")
    try:
        os.killpg(proc.pid, signal.SIGTERM)
        until = time.monotonic() + 20
        while time.monotonic() < until:
            try:
                rows = process_rows(proc.pid)
                if not any(int(x[2]) == proc.pid and not x[4].startswith("Z")
                           for x in rows.values()):
                    break
            except (OSError, subprocess.SubprocessError, RuntimeError):
                pass
            time.sleep(.5)
        os.killpg(proc.pid, signal.SIGKILL)
    except ProcessLookupError:
        pass
    proc.wait(timeout=15)


def control():
    start = int(Path("start").read_text())
    deadline = int(Path("deadline").read_text())
    gpu = os.environ["CUDA_VISIBLE_DEVICES"]
    if not gpu.isdecimal() or int(Path("baseline").read_text()) != 0:
        raise RuntimeError("expected one visible device and an empty initial directory")
    if not 0 < deadline-start <= 23*3600 or time.time() < start:
        raise RuntimeError("invalid time budget")
    if not os.path.ismount("/data") or os.stat(".").st_dev != os.stat("/data").st_dev:
        raise RuntimeError("unexpected data volume")
    end = deadline-120
    monotonic_end = time.monotonic() + end-time.time()
    worker = None
    previous = None
    try:
        while True:
            if halt:
                return 130
            if time.time() >= end or time.monotonic() >= monotonic_end:
                return 124
            used, free = usage()
            if used >= LIMIT or free < RESERVE:
                append("resources.jsonl", dict(at=time.time(), bytes=used, free=free, exit=125))
                return 125
            if worker is None:
                if halt or time.time() >= end:
                    return 124
                worker = subprocess.Popen(["./runenv/bin/python", "-Bu", "flow.py"],
                                          start_new_session=True, stdin=subprocess.DEVNULL)
                Path("pid").write_text(str(worker.pid))
                print("started", worker.pid, flush=True)
            rows = process_rows(worker.pid)
            apps = gpu_rows(gpu, rows)
            names = ({k: v[:4]+v[5:] for k,v in rows.items()}, {k:v[0] for k,v in apps.items()})
            if previous != names:
                append("names.log", dict(at=time.time(), ps=rows, gpu=apps))
                previous = names
            rc = status(worker)
            append("resources.jsonl", dict(at=time.time(), bytes=used, free=free,
                   mib=sum(v[1] or 0 for v in apps.values()), gpu_pids=sorted(apps), exit=rc))
            if rc is not None:
                return rc
            for _ in range(10):
                if halt or time.monotonic() >= monotonic_end or status(worker) is not None:
                    break
                time.sleep(1.)
    finally:
        cleanup(worker)


def main():
    os.umask(0o077)
    with open("guard.lock", "a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            return 75
        for sig in (signal.SIGTERM, signal.SIGINT):
            signal.signal(sig, stop)
        signal.signal(signal.SIGHUP, signal.SIG_IGN)
        Path("guard.pid").write_text(str(os.getpid()))
        old = Path("guard.exit")
        if old.exists():
            old.rename(f"guard.{time.time_ns()}.exit")
        code = 125
        try:
            code = control()
        except Exception as exc:
            print("supervisor failure", type(exc).__name__, str(exc), flush=True)
        finally:
            append("resources.jsonl", dict(at=time.time(), guard_exit=code))
            old.write_text(str(code)+"\n")
            print("finished", code, flush=True)
        return code


if __name__ == "__main__":
    sys.exit(main())
