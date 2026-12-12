"""Use the full catalog while learning, and optionally withdraw it at serving time."""
import sys
from pathlib import Path
import torch
import math
import torch.nn.functional as F

HERE=Path(__file__).resolve().parent
ROOT=HERE.parent
def stage(i):
    return ROOT/(("phase" if (ROOT/"phase63").is_dir() else "trial")+str(i))
sys.path.insert(0,str(stage(63)))
from partition import (Job,ALPHABET,check,prompt,Bank,Apply,Direct,fit,
                       support,cached_block,reconstruct)
from revision import code,initial_scores

LEARN=("long","uniform","own","short")
BASE=("frozen","vote",*LEARN)
ARMS=(*BASE,"restore","random")


def brief(text):
    return "Identify the user's service intent.\nRequest: "+text+"\nIntent:"


def store(where,t,x,v,y):
    record=dict(t=t,x=x.cpu(),v=v.cpu(),y=torch.tensor(y))
    path=where/f"short{t}.pt"
    assert not path.exists()
    torch.save(record,path)
    return path.stat().st_size


def read(where,t,device):
    d=torch.load(where/f"short{t}.pt",map_location=device,weights_only=True)
    assert set(d)=={"x","v","y","t"} and d["t"]==t
    return d


class Dual:
    def __init__(self):
        self.teacher=Bank()
        self.student=Bank()
        self.w={}

    def before(self,lf,x):
        p={a:lf["y"].tolist() for a in BASE}
        if self.w:
            p["vote"]=self.teacher.infer(lf["x"],lf["v"])[0].tolist()
            for a in LEARN:
                q=lf["x"] if a=="long" else x
                p[a]=(q@self.w[a]).argmax(1).tolist()
        return p

    def after(self,t,lf,x,v,mask):
        self.teacher.add(lf["x"],mask,lf["v"])
        self.student.add(x,mask,v)
        y=reconstruct(self.teacher,t)[0]
        own=reconstruct(self.student,t)[0]
        dx=self.student.x
        p=torch.where(self.student.mask,.9/7,.1/70).log()
        self.w["long"]=fit(self.teacher.x,code(y))
        self.w["short"]=fit(dx,code(y))
        self.w["own"]=fit(dx,code(own))
        self.w["uniform"]=fit(dx,p-p.mean(1,keepdim=True))
        return y,own

    def offset(self,a,job):
        if a=="frozen":
            return None
        if a=="vote":
            return Apply(self.teacher,"vote",job)
        return Direct(job,self.w[a])

    def sizes(self):
        return dict(long=self.teacher.footprint(),short=self.student.footprint(),
                    params=self.w["short"].numel(),params_bytes=self.w["short"].numel()*4)
