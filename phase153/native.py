"""Tap a decision-token expert layer while keeping all later native layers active."""
import sys
from pathlib import Path
import json
from contextlib import ExitStack
import torch
from torch.nn import functional as F
from safetensors import safe_open
ROOT=Path(__file__).resolve().parent.parent
sys.path.insert(0,str(ROOT/'trial35'))
from engine import Native


class Weights:
    def __init__(self,path=Path('weights')):
        self.path=path
        self.ids=json.loads((path/'model.safetensors.index.json').read_text())['weight_map']
        self.stack=ExitStack()
        self.files={}

    def value(self,key):
        f=self.ids[key]
        if f not in self.files:
            self.files[f]=self.stack.enter_context(safe_open(self.path/f,framework='pt',device='cpu'))
        return self.files[f].get_tensor(key).to('cuda')

    def read(self,i,k):
        key=f'model.layers.{i}.{k}.weight'
        w=self.value(key)
        if key+'_scale_inv' in self.ids:
            u=self.value(key+'_scale_inv')
            assert w.dtype==torch.float8_e4m3fn and u.shape==(len(w)//128,w.shape[1]//128)
            w=(w.float().reshape(len(u),128,u.shape[1],128)*u[:,None,:,None].float()).reshape_as(w)
        return w.float()

    def aux(self,layer):
        result=torch.empty((128,1536,2048),device='cuda',dtype=torch.bfloat16)
        for e in range(128):
            for j,k in enumerate(('gate_proj','up_proj')):
                result[e,j*768:(j+1)*768].copy_(self.read(layer,f'mlp.experts.{e}.{k}'))
        return result

    def close(self):
        self.stack.close()


def new_model():
    original=sys.executable
    try:
        sys.executable='python'
        live=Native(answers=('Y','N'))
    finally:
        sys.executable=original
    assert [live.tok.decode([i]) for i in live.options]==['Y','N']
    return live


class Middle:
    def __init__(self,live,weights):
        self.live=live
        self.w=weights.aux(23)
        self.delta=None
        self.features=[]
        mlp=live.root.model.layers[23].mlp
        self.hooks=[mlp.gate.register_forward_hook(self.router),mlp.register_forward_hook(self.inject)]

    def router(self,layer,args,out):
        runner=self.live.runner
        n=len(runner.input_batch.req_ids)
        self.ends=runner.query_start_loc.gpu[1:n+1].long()-1
        x=args[0][self.ends].contiguous()
        wt,ids,_=self.live.topk(x,out[0][self.ends].contiguous(),8,True)
        self.ids=ids.long()
        proj=torch.bmm(self.w.index_select(0,self.ids.flatten()),x.repeat_interleave(8,0).unsqueeze(2))
        gate,up=proj.view(n,8,1536).chunk(2,dim=2)
        self.z=(F.silu(gate)*up).float()*wt[:,:,None]
        self.features.append((self.ids,self.z))

    def inject(self,layer,args,out):
        if self.delta is not None:
            add=self.delta(self.ids,self.z)
            assert add.shape==(len(self.ends),2048)
            out[self.ends]=(out[self.ends].float()+add).to(out.dtype)
        return out

    def clear(self):
        self.features.clear()

    def close(self):
        for h in self.hooks:
            h.remove()
        self.clear()


def cleanup():
    if torch.distributed.is_initialized():
        torch.distributed.destroy_process_group()
