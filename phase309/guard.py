"""One time/storage guard for the two allocated workers. Invoke from the trial directory."""
from pathlib import Path
import os, fcntl, time, json, shutil, subprocess, signal, sys
from contextlib import ExitStack

root=Path.cwd()
def usage():
    for _ in range(3):
        p=subprocess.run(['du','-sB1','.'],capture_output=True,text=True)
        if p.returncode==0:return int(p.stdout.split()[0])
        time.sleep(.4)
    raise RuntimeError('disk sample unavailable')
def control():
    start=int(Path('start').read_text())
    deadline=int(Path('deadline').read_text())
    assert deadline-start==82800 and 0<=time.time()-start<82000
    assert root.stat().st_dev==Path('/data').stat().st_dev and root.parent.name=='runner-local'
    assert Path('ready').read_text().strip()==Path('rev').read_text().strip()
    assert Path('cohort.json').exists() and Path('PLAN.md').is_file()
    assert os.environ['HOME']==str(root/'home') and Path('baseline').read_text().strip()=='0'
    assert usage()<39000000000 and shutil.disk_usage(root).free>250000000000
    children={}
    def stop(*_):
        raise RuntimeError('guard interrupted')
    signal.signal(signal.SIGTERM,stop)
    signal.signal(signal.SIGINT,stop)
    with ExitStack() as stack:
        fd=stack.enter_context(open('../state/control.lock','a'))
        fcntl.flock(fd,fcntl.LOCK_EX|fcntl.LOCK_NB)
        gpus=['5','7']
        for device in gpus:
            free=int(subprocess.check_output(['nvidia-smi','-i',device,'--query-gpu=memory.free','--format=csv,noheader,nounits']))
            print('memory',device,free,flush=True)
            assert free>=53000
        try:
            for device in gpus:
                if Path('output',device+'.done').exists():continue
                log=stack.enter_context(open('worker'+device+'.log','a',buffering=1))
                remaining=str(int(deadline-time.time()-100))+'s'
                proc=subprocess.Popen(['timeout','-k','20s',remaining,'./runenv/bin/python','-B','-u','run.py'],stdout=log,stderr=subprocess.STDOUT,
                    env={**os.environ,'CUDA_VISIBLE_DEVICES':device,'SLOT':device,'PYTORCH_CUDA_ALLOC_CONF':'expandable_segments:True'},
                    start_new_session=True)
                Path('pid'+device).write_text(str(proc.pid))
                print('spawn',device,proc.pid,flush=True)
                children[device]=proc
            while True:
                n=usage()
                now=time.time()
                exits={k:p.poll() for k,p in children.items()}
                with open('resources.jsonl','a') as h:
                    print(json.dumps(dict(at=now,bytes=n,exit=exits)),file=h)
                if n>=39000000000 or shutil.disk_usage(root).free<250000000000 or now>=deadline-150:
                    raise RuntimeError('resource stop')
                if all(x is not None for x in exits.values()):break
                time.sleep(10)
            return int(any(exits.values()))
        finally:
            for p in children.values():
                if p.poll() is None:
                    try:os.killpg(p.pid,signal.SIGTERM)
                    except ProcessLookupError:pass
            for p in children.values():
                try:p.wait(timeout=15)
                except subprocess.TimeoutExpired:
                    try:os.killpg(p.pid,signal.SIGKILL)
                    except ProcessLookupError:pass

if __name__=='__main__':
    code=1
    try:code=control()
    finally:Path('guard.exit').write_text(str(code))
    sys.exit(code)
