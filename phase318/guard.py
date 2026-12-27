"""Independent CPU time and space guard, using the same run lock as the GPU trials."""
from pathlib import Path
import fcntl
import json
import os
import shutil
import signal
import subprocess
import sys
import time

def usage():
    for _ in range(3):
        p=subprocess.run(['du','-sB1','.'],capture_output=True,text=True)
        if not p.returncode:return int(p.stdout.split()[0])
        time.sleep(.3)
    raise RuntimeError('storage unavailable')

def check():
    root=Path.cwd()
    assert root.stat().st_dev==Path('/data').stat().st_dev
    assert not os.environ.get('CUDA_VISIBLE_DEVICES')
    assert Path('baseline').read_text().strip()=='0'
    assert os.environ['HOME']==str(root/'home')
    t0=int(Path('start').read_text())
    end=int(Path('deadline').read_text())
    assert end-t0==7200 and t0<=time.time()<end-90
    def interrupted(*_):raise RuntimeError('stop')
    signal.signal(signal.SIGTERM,interrupted)
    signal.signal(signal.SIGINT,interrupted)
    with open('../state/control.lock','a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        assert usage()<1000000000 and shutil.disk_usage(root).free>250000000000
        p=subprocess.Popen(['timeout','-k','15s',str(int(end-time.time()-60))+'s',
                           './runenv/bin/python','-B','-u','run.py'],start_new_session=True)
        Path('pid').write_text(str(p.pid))
        try:
            while True:
                status=p.poll()
                n=usage()
                at=time.time()
                with open('resources.jsonl','a') as out:
                    print(json.dumps(dict(at=at,bytes=n,code=status)),file=out)
                if n>=1000000000 or shutil.disk_usage(root).free<250000000000 or at>=end-80:
                    raise RuntimeError('limit')
                if status is not None:return status
                time.sleep(6.)
        finally:
            if p.poll() is None:
                try:os.killpg(p.pid,signal.SIGTERM)
                except ProcessLookupError:pass
                try:p.wait(timeout=16)
                except subprocess.TimeoutExpired:
                    try:os.killpg(p.pid,signal.SIGKILL)
                    except ProcessLookupError:pass

if __name__=='__main__':
    code=1
    try:code=check()
    finally:Path('guard.exit').write_text(str(code))
    sys.exit(code)
