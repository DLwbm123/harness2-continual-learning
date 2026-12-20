"""Replay launcher. Use from the compute root, inside a provisioned offline setup."""
import fcntl
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import time

os.umask(0o077)
h=Path('trial300')
out=subprocess.check_output
stage=int(sys.argv[1])
assert stage==0 and not (h/"output"/"done0.json").exists()
assert h.stat().st_dev==Path('/data').stat().st_dev and shutil.disk_usage(h).free>260_000_000_000
if not (h/'start').exists():
    assert stage==0 and not list(h.glob('pid*')) and not (h/'budget.json').exists()
    with tempfile.TemporaryFile(dir=h) as f:
        f.write(b'test')
        f.flush()
        f.seek(0)
        assert f.read()==b'test'
    for k in ['output','record','cache','tmp','config']:
        (h/k).mkdir(exist_ok=True)
    base=int(out(['du','-s','-B1','.']).split()[0])-int(out(['du','-s','-B1',str(h)]).split()[0])
    now=int((h/"origin").read_text())
    for name,v in [('baseline',base),('start',now),('deadline',now+14400)]:
        with (h/name).open('x') as stream:
            stream.write(str(v))
idx=max([0]+[int(p.name[3:]) for p in h.glob('pid*')])+1
if idx>1:
    assert (h/f'exit{idx-1}').exists()
assert not (h/f'output/done{stage}.json').exists()
assert not (h/'feedback.json').exists()
assert time.time()+300<int((h/'deadline').read_text())
free=int(out(['nvidia-smi','-i','4','--query-gpu=memory.free','--format=csv,noheader,nounits']))
assert free>20000
with open('state/control.lock','a') as fh:
    fcntl.flock(fh,fcntl.LOCK_EX|fcntl.LOCK_NB)
    (h/'mode').write_text(str(stage))
with open(h/f'run{idx}.log','xb') as log:
    p=subprocess.Popen(['bash','trial300/start.sh',str(idx)],stdin=subprocess.DEVNULL,
                       stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
    (h/f'pid{idx}').write_text(str(p.pid))
    print('started',p.pid,'attempt',idx)
