"""Host-only launch gate. Does not change how predictions or scores are computed."""
import os
import subprocess
import time
from pathlib import Path

def free_mib():
    d=os.environ['SLOT']
    assert d in ('5','7') and os.environ['CUDA_VISIBLE_DEVICES']==d
    return int(subprocess.check_output(['nvidia-smi','-i',d,'--query-gpu=memory.free',
                                        '--format=csv,noheader,nounits'],text=True).strip())

def wait_for_room(min_mib=56500):
    cutoff=int(Path('deadline').read_text())
    pause=15
    while time.time()<cutoff-120:
        amount=free_mib()
        print('available before load',amount,'MiB, need',min_mib,flush=True)
        if amount>=min_mib:return
        time.sleep(min(pause,max(1.,cutoff-time.time()-120)))
        pause=min(120,pause*2)
    raise TimeoutError('insufficient memory by cutoff')
