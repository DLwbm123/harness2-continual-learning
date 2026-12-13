"""Fixed probes for the two final M-only readouts. No labels or model selection."""
from pathlib import Path
import sys
import time
import json
import numpy as np
import torch
from torch import nn
import torch.nn.functional as F
HERE=Path(__file__).resolve().parent
ROOT=HERE.parent
sys.path.insert(0,str(ROOT/"trial114"))
from views import stage,read
sys.path.insert(0,str(stage(56)))
from policy import Job,heads,Offset
sys.path.insert(0,str(stage(112)))
from design import prompt


class Deploy(Offset):
    def __init__(self,job,w):
        nn.Module.__init__(self)
        self.u,self.b=job.u,job.b
        self.w=w

    def forward(self,ids,z,h):
        rms=(h.square().mean(1,keepdim=True)+1.e-6).sqrt()
        score=F.normalize(h)@self.w
        if score.shape[1]==1:
            gap=5*(2*score-1)
            return (torch.cat((gap/2,-gap/2),1)*rms-h@self.u.T)@self.b
        return (score*rms)@self.b


@torch.no_grad()
def main():
    assert torch.cuda.device_count()==1 and not (HERE/"complete.json").exists()
    start=time.monotonic()
    origin=sys.executable
    try:
        sys.executable="python"
        job=Job(HERE,"YN")
    finally:
        sys.executable=origin
    from vllm import SamplingParams
    log={}
    for name,letters in (("dialog","YN"),("core","ABCD")):
        with np.load(ROOT/"trial115"/(name+"_audit.npz"),allow_pickle=False) as f:
            idx,y,w=f["ids"],f["pred"],torch.as_tensor(f["w"],device="cuda",dtype=torch.float)
        if name=="dialog":
            prompts=read()[0][0]
            qs=[prompts[j] for j in idx]
        else:
            m=job.model
            m.options=[m.tok.encode(c,add_special_tokens=False)[0] for c in letters]
            assert [m.tok.decode([t]) for t in m.options]==list(letters)
            m.params=SamplingParams(temperature=0,max_tokens=1,allowed_token_ids=m.options)
            m.head=(m.norm.weight.detach().clone(),m.root.lm_head.weight.detach()[m.options].clone())
            job.u,job.b=heads(m.head)
            data=json.loads((ROOT/"trial116"/"inputs.json").read_text())
            qs=[prompt(data["q"][j],0) for j in idx]
        _,_,pred=job.model.collect(qs,Deploy(job,w),progress=256)
        actual=pred.cpu().numpy()
        if name=="dialog":
            actual=(actual==0)
        log[name]=dict(n=len(y),equal=int((y==actual).sum()),
                       tokens=sum(len(job.model.tok.apply_chat_template([dict(role="user",content=q)],
                            tokenize=True,add_generation_prompt=True)) for q in qs))
        print("audit",name,log[name],flush=True)
    log.update(seconds=time.monotonic()-start,peak=torch.cuda.max_memory_allocated())
    (HERE/"complete.json").write_text(json.dumps(log,indent=2)+"\n")
    if torch.distributed.is_initialized():torch.distributed.destroy_process_group()


if __name__=="__main__":
    main()
