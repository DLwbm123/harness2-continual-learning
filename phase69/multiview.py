"""One multilingual single token per in-scope service. Order is fixed by public metadata."""
import torch
from torch import nn
import torch.nn.functional as F
import math
from pathlib import Path
import sys

HERE=Path(__file__).resolve().parent
ROOT=HERE.parent
def stage(i):
    return ROOT/(("phase" if (ROOT/"phase64").is_dir() else "trial")+str(i))
sys.path.insert(0,str(stage(64)))
from transfer import (Bank,Job,prompt,brief,initial_scores,Direct,fit,reconstruct)
from revision import Offset
from catalog import canonical
WORLDS=("domain","moving")
BASE=("frozen","vote","long","uniform","own","short")
ARMS=(*BASE,"restore","random")

ALPHABET="ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789αβγδεζηθικλμνξοπρςστυφχψωΑΒΓΔΕΖΗΘΙΚΛΜΝΞΟΠΡΣΤΥΦΧΨΩАБВГДЕЖЗИЙКЛМНОПРСТУФХЦЧШЩЪЫЬЭЮЯабвгдеж"
assert len(ALPHABET)==len(set(ALPHABET))==150


def menu(terms):
    assert len(set(terms))==len(terms)==len(ALPHABET)
    return ("Assign the request to its most specific service intent. Output one code only.\n"+
            "\n".join(c+" "+s.replace("_"," ") for c,s in zip(ALPHABET,terms,strict=True))+"\nRequest: ")


def support(receipts,table,device):
    allowed=torch.tensor(receipts,device=device)[:,None]==torch.tensor(table,device=device)[None]
    assert (allowed.sum(1)==15).all()
    return allowed


def choose(counts,raw,allowed=None):
    if allowed is not None:
        counts=counts.masked_fill(~allowed,-1)
    return raw.masked_fill(counts!=counts.amax(1,keepdim=True),-torch.inf).argmax(1)


def targets(y,k=150):
    return math.log(9*(k-1))*(F.one_hot(y,num_classes=k).float()-1/k)



def verify(d):
    assert set(d)=={"terms","train","test","tables"}
    assert len(d["train"])==len(d["tables"])==7
    assert all(len(t)==150 and all(t.count(i)==15 for i in range(10)) for t in d["tables"])
    all_text=[r["text"] for b in d["train"] for r in b]+d["test"]
    assert len({canonical(s) for s in all_text})==len(all_text)
    assert all(set(r)=={"text","domain","moving"} for b in d["train"] for r in b)
    assert all(r["domain"]==r["moving"] for r in d["train"][0])
    return menu(d["terms"])


class Vote(Offset):
    def __init__(self,store,job):
        nn.Module.__init__(self)
        self.store,self.u,self.b=store,job.u,job.b

    def forward(self,ids,z,h):
        scale=(h.square().mean(1,keepdim=True)+1.e-6).sqrt()
        near=self.store.neighbors(F.normalize(h))
        y=choose(self.store.mask[near].sum(1),h@self.u.T/scale)
        score=F.one_hot(y,num_classes=len(ALPHABET)).float()*5.
        return (score*scale-h@self.u.T)@self.b


class TwoViews:
    def __init__(self):
        self.teacher=Bank()
        self.student=Bank()
        self.w={}

    def before(self,long,short):
        p={a:long["y"] for a in BASE}
        if self.w:
            near=self.teacher.neighbors(long["x"])
            p["vote"]=choose(self.teacher.mask[near].sum(1),long["v"]).tolist()
            for a,w in self.w.items():
                features=long if a=="long" else short
                p[a]=(features["x"]@w).argmax(1).tolist()
        return p

    def after(self,t,long,short,mask):
        self.teacher.add(long["x"],mask,long["v"])
        self.student.add(short["x"],mask,short["v"])
        teacher=reconstruct(self.teacher,t)[0]
        own=reconstruct(self.student,t)[0]
        x=self.student.x
        p=torch.where(self.student.mask,.9/15,.1/135).log()
        self.w["long"]=fit(self.teacher.x,targets(teacher))
        self.w["short"]=fit(x,targets(teacher))
        self.w["own"]=fit(x,targets(own))
        self.w["uniform"]=fit(x,p-p.mean(1,keepdim=True))
        return teacher,own

    def offset(self,a,job):
        if a=="frozen":
            return None
        if a=="vote":
            return Vote(self.teacher,job)
        return Direct(job,self.w[a])
