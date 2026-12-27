"""No trainer. Complete the final checkpoint comparisons before the retention probes."""
import os
import time
from common import OUT,save,stamp
from launcher import launch,environment

def main():
    slot=os.environ['SLOT']
    environment(slot)
    for stage in (6,2):
        for stream in (3128800,3129800):
            label=f'{slot}.{stage}.{stream}'
            os.environ.update(AT=str(stage),STREAM=str(stream),LABEL=label)
            launch(slot,'check.py',label+'.score')
    save(OUT/(slot+'.done'),dict(at=time.time()))
    stamp('complete')

if __name__=='__main__':main()
