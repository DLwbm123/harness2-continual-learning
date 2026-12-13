"""Actual native, one-token queries. Delayed controls are short-side matrix predictions only."""
from pathlib import Path
import json
import sys
HERE=Path(__file__).resolve().parent
ROOT=HERE.parent
sys.path.insert(1,str(ROOT/("phase94" if (ROOT/"phase94").is_dir() else "trial94")))
from plan94 import stage,SIZE
from loop94 import run
from online import Job,assign,ALPHABET,BANK,menu,bank_menu,prompt,brief,passage


class Native:
    native=True

    def __init__(self,w,job):
        bank=w=="bank"
        self.job=job
        assign(job,BANK if bank else ALPHABET)
        source=json.loads((stage(58 if bank else 69)/"inputs.json").read_text())
        self.head=(bank_menu if bank else menu)(source["terms"])
        self.requests=[r["text"] for b in source["train"] for r in b]
        assert len(self.requests)==SIZE[w]

    def get(self,tag,ids,pick,weight):
        if pick is None:
            questions=[brief(self.requests[i]) for i in ids]
        else:
            assert len(set(pick))==len(pick) and min(pick)>=0 and max(pick)<len(ids)
            questions=[prompt(self.head,self.requests[ids[i]]) for i in pick]
        return passage(self.job,tag,questions,weight)


if __name__=="__main__":
    run(HERE,Job(HERE,ALPHABET),Native)
