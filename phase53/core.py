"""Counterfactual training on a last-token feature block. Keep original weights read-only."""
from pathlib import Path
import sys
import time
import json
import torch

ROOT=Path(__file__).resolve().parent.parent
def phase(n):
    return ROOT/(("phase" if (ROOT/"phase43").is_dir() else "trial")+str(n))
sys.path.insert(0,str(phase(45)))
from storage import Runtime,ops,ridge,scale,data,inputs,map_to_offset,cached
from protect import head_parts,Offset
from fit import base_state


class Run:
    def __init__(self,where):
        self.t0=time.monotonic()
        self.where=where
        assert not (where/"labels.json").exists()
        self.model=Runtime(answers=("true","false"))
        assert [self.model.tok.decode([v]) for v in self.model.options]==["true","false"]
        self.model.tok=ops.Syntax(self.model.tok)
        self.info=dict(parts=[])
        self.head=self.model.head
        self.scales=None

    @torch.no_grad()
    def collect(self,name,queries,adapter=None):
        tick=time.monotonic()
        print("reading",name,len(queries),flush=True)
        feats,values,pred=self.model.collect(queries,adapter,progress=2048)
        assert torch.isfinite(values).all() and len(pred)==len(queries)
        n=sum(len(self.model.tok.apply_chat_template([dict(role="user",content=q)],
                            tokenize=True,add_generation_prompt=True)) for q in queries)
        self.info["parts"].append(dict(name=name,n=len(queries),tokens=n,seconds=time.monotonic()-tick))
        return feats,(pred==0).tolist()

    def encode(self,queries):
        feats,_=self.collect("training",queries)
        if self.scales is None:
            self.scales=scale(feats)
        return feats

    def adapter(self,w):
        return map_to_offset(w,self.scales,self.head,"shared")

    def finish(self,raw):
        (self.where/"decisions.jsonl").write_text("".join(json.dumps(r)+"\n" for r in raw))
        self.info.update(seconds=time.monotonic()-self.t0,peak=torch.cuda.max_memory_allocated())
        (self.where/"complete.json").write_text(json.dumps(self.info,indent=2)+"\n")
        if torch.distributed.is_initialized():
            torch.distributed.destroy_process_group()


def assign(rows,k,values):
    assert len(rows)==len(values)
    for row,answer in zip(rows,values,strict=True):
        assert type(answer) is bool and k not in row
        row[k]=answer
