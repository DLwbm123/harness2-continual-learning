"""Disk, GPU and time guards for one local process tree. Run from the project root."""
import fcntl
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import tempfile
import time

HERE=Path(sys.argv[1]).resolve()
ROOT=Path.cwd()
CLOCK=HERE/"budget.json"
LIMIT=48_000_000_000
FLOOR=250_000_000_000
BASE=43_305_177_088


def usage():
    for _ in range(3):
        p=subprocess.run(["du","-s","-B1","."],capture_output=True,text=True,env={**os.environ,"LC_ALL":"C"})
        if p.returncode==0:
            return int(p.stdout.split()[0])
        if not all("./tmp/" in line and "No such file or directory" in line for line in p.stderr.splitlines()):
            raise RuntimeError(p.stderr[:400])
    raise RuntimeError("disk scan unavailable")


def monitor():
    os.umask(0o077)
    with open("state/control.lock","a") as fd:
        fcntl.flock(fd,fcntl.LOCK_EX|fcntl.LOCK_NB)
        assert HERE.parent==ROOT and ROOT.stat().st_dev==Path("/data").stat().st_dev
        with tempfile.TemporaryFile(dir=HERE) as f:
            f.write(b"mount probe")
            f.flush()
            f.seek(0)
            assert f.read()==b"mount probe"
        gpu = os.environ.get("GPU_INDEX","2")
        free=int(subprocess.check_output(["nvidia-smi","-i",gpu,"--query-gpu=memory.free","--format=csv,noheader,nounits"]))
        assert free>=int(os.environ.get("MIN_FREE","64000")),free
        os.environ.update(CUDA_DEVICE_ORDER="PCI_BUS_ID",CUDA_VISIBLE_DEVICES=gpu,
                          OMP_NUM_THREADS="4",MKL_NUM_THREADS="4",OPENBLAS_NUM_THREADS="4")
        first = not CLOCK.exists()
        if first:
            start=time.time()
            stop=start+min(86400,int(os.environ.get("BUDGET_SECONDS","7200")))
            if "SERIES_DEADLINE" in os.environ:
                stop=min(stop,float(os.environ["SERIES_DEADLINE"]))
            budget=dict(start=start,deadline=stop,
                        baseline=usage(),expected=int(os.environ.get("EXPECTED_BYTES","250000000")),
                        series_baseline=BASE,device=gpu)
            CLOCK.write_text(json.dumps(budget))
        budget=json.loads(CLOCK.read_text())
        def check():
            now=time.time()
            used=usage()
            fs=os.statvfs(".")
            available=fs.f_bavail*fs.f_frsize
            with open(HERE/"storage.jsonl","a") as f:
                f.write(json.dumps(dict(at=now,used=used,delta=used-budget["baseline"],
                                        free=available))+"\n")
            margin=max(50_000_000,budget["expected"] if first else 0)
            assert used+margin<LIMIT and used+margin-BASE<49_000_000_000 and available>FLOOR+margin
            assert ROOT.stat().st_dev==Path("/data").stat().st_dev
            assert now+30<budget["deadline"]
        check()
        first=False
        print("launch",time.time(),gpu,free,budget["deadline"],flush=True)
        remaining=int(budget["deadline"]-time.time())-30
        assert remaining>=1
        def stop(*_):
            raise SystemExit(143)
        signal.signal(signal.SIGTERM,stop)
        p=subprocess.Popen(["timeout","-k","10s",str(remaining)+"s","python","-u",
                            str(HERE.relative_to(ROOT)/"experiment.py")],start_new_session=True,
                            stdin=subprocess.DEVNULL)
        try:
            while True:
                try:
                    status=p.wait(timeout=15)
                    break
                except subprocess.TimeoutExpired:
                    check()
        finally:
            if p.poll() is None:
                os.killpg(p.pid,signal.SIGTERM)
                try:
                    p.wait(timeout=12)
                except subprocess.TimeoutExpired:
                    os.killpg(p.pid,signal.SIGKILL)
                    p.wait()
        print("finished",time.time(),status,usage(),flush=True)
        return status


if __name__=="__main__":
    sys.exit(monitor())
