"""Capture a pair of states at one decoder block. Inject an additional branch only on decision positions."""
import json
from pathlib import Path
import sys
import torch
import torch.nn.functional as F
from safetensors import safe_open
HERE=Path(__file__).resolve().parent
ROOT=HERE.parent
def stage(i):
    return ROOT/(("phase" if (ROOT/"phase64").is_dir() else "trial")+str(i))
sys.path.insert(0,str(stage(64)))
from transfer import (Job,Direct,ALPHABET,check,prompt,brief,initial_scores,fit,code,Bank,
                      support,reconstruct)

DEPTH=31
RANK=64
MODES=("none","mean","linear","random","source","served","selected","transfer")
LEARNED=MODES[2:-1]
SPARSE=MODES[4:-1]
POINTS=(0,3,6)


def gate_up(layer):
    path=Path("weights")
    files=json.loads((path/"model.safetensors.index.json").read_text())["weight_map"]
    result=torch.empty(128,1536,2048,device="cuda",dtype=torch.bfloat16)
    for e in range(128):
        for i,which in enumerate(("gate_proj","up_proj")):
            name=f"model.layers.{layer}.mlp.experts.{e}.{which}.weight"
            with safe_open(path/files[name],framework="pt",device="cpu") as f:
                w=f.get_tensor(name).to("cuda")
            key=name+"_scale_inv"
            with safe_open(path/files[key],framework="pt",device="cpu") as f:
                scale=f.get_tensor(key).to("cuda")
            assert w.dtype==torch.float8_e4m3fn and scale.shape==(6,16)
            full=w.float().reshape(6,128,16,128)*scale.float()[:,None,:,None]
            result[e,i*768:(i+1)*768].copy_(full.reshape(768,2048))
    return result


def rms(h):
    return (h.square().mean(1,keepdim=True)+1.e-6).sqrt()


class Intervention:
    def __init__(self,job):
        self.model=job.model
        self.layer=self.model.root.model.layers[DEPTH]
        assert len(self.model.root.model.layers)==48 and len(self.model.root.model.layers)-DEPTH-1==16
        self.w=gate_up(DEPTH)
        self.hooks=[self.layer.mlp.gate.register_forward_hook(self.gate),
                    self.layer.register_forward_hook(self.update)]
        self.values=[]

    def gate(self,layer,args,result):
        runner=self.model.runner
        n=len(runner.input_batch.req_ids)
        self.ends=runner.query_start_loc.gpu[1:n+1].long()-1
        x=args[0][self.ends].contiguous()
        logits=result[0][self.ends].contiguous()
        weight,ids,_=self.model.topk(x,logits,8,True)
        self.ids=ids.long()
        self.x=x.float()
        if self.mode in ("capture",*SPARSE):
            mat=self.w.index_select(0,self.ids.flatten())
            mix=torch.bmm(mat,x.repeat_interleave(8,0)[:,:,None]).view(n,8,1536)
            g,u=mix.chunk(2,dim=-1)
            self.z=(F.silu(g)*u).float()*weight[:,:,None]
        else:
            self.z=None

    def update(self,layer,args,result):
        main,skip=result
        m=main[self.ends].float()
        h=m+skip[self.ends].float()
        scale=rms(h)
        y=h/scale
        pos=self.cursor
        self.cursor+=len(h)
        if self.mode=="capture":
            self.values.append(dict(x=self.x,ids=self.ids,z=self.z,h=y))
            return
        if self.mode=="none":
            approx=torch.zeros_like(y)
        elif self.mode=="transfer":
            ref=self.target[pos:self.cursor]
            assert ref.shape==y.shape
            approx=ref-y
        else:
            approx=self.learner.predict(self.mode,self.x,self.ids,self.z)
        if self.mode!="none":
            main[self.ends]=(m+approx*scale).to(main.dtype)
        actual=main[self.ends].float()+skip[self.ends].float()
        self.measured.append(actual/rms(actual))
        if self.mode in SPARSE:
            chosen=self.learner.chosen[self.mode]
            self.usage.append(torch.isin(self.ids,self.ids.new_tensor(chosen)).any(1))

    def run(self,job,name,qs,mode="capture",head=None,target=None,learner=None):
        self.target=target if mode in ("transfer","capture") else None
        self.mode,self.learner=mode,learner
        self.cursor=0
        self.values=[]
        self.measured=[]
        self.usage=[]
        # Non-privileged branches record their altered states without accessing
        # the teacher. Comparison to the teacher is a measurement only.
        edit=Direct(job,head) if head is not None else None
        feats,out=job.forward(name,qs,edit)
        assert self.cursor==len(qs)
        if mode=="capture":
            record={k:torch.cat([v[k] for v in self.values]) for k in self.values[0]}
            self.values=[]
            record["end"],record["v"]=initial_scores(feats,job.u)
            return out,record
        actual=torch.cat(self.measured)
        self.measured=[]
        self.target=None
        return out,dict(mse=float((actual-target).square().mean()),
                        used=int(torch.cat(self.usage).sum()) if self.usage else 0,
                        rounding=sum(i!=j for i,j in zip(edit.pred,out,strict=True)) if edit else None)


def length(x):
    return x.square().sum(1).mean().clamp_min(1.e-12).sqrt()


def sparse(ids,z,scales,choice):
    lookup=ids.new_full((128,),len(choice))
    lookup[choice]=torch.arange(len(choice),device=ids.device)
    slots=lookup[ids]
    i,j=(slots<len(choice)).nonzero(as_tuple=True)
    term=z.new_zeros((len(z),len(choice),768))
    term[i,slots[i,j]]=z[i,j]/scales[ids[i,j],None]
    return term.flatten(1)


class Model:
    def __init__(self,device):
        g=torch.Generator(device=device).manual_seed(671)
        self.proj=torch.randn(2048,3072,device=device,generator=g)
        self.scale=torch.ones(128,device=device)
        self.w={}

    def learn(self,x,ids,z,source_ids,d):
        self.mean=d.mean(0)
        center=d-self.mean
        c=center.double()
        eig,u=torch.linalg.eigh(c.T@c)
        self.basis=u[:,-RANK:].float()
        target=center@self.basis
        gains={}
        counts=[torch.bincount(i.flatten(),minlength=128).tolist() for i in (source_ids,ids)]
        for e in range(128):
            if counts[1][e]==0:
                continue
            i,j=(ids==e).nonzero(as_tuple=True)
            v=z[i,j]
            self.scale[e]=length(v)
            even=i%2==0
            if min(int(even.sum()),int((~even).sum()))<8:
                continue
            a=v/self.scale[e]
            b=target[i]
            w=fit(a[even],b[even])
            gains[e]=float(b[~even].square().sum()-(b[~even]-a[~even]@w).square().sum())
        assert len(gains)>=4
        frequent=lambda p:sorted(range(128),key=lambda i:(-p[i],i))[:4]
        self.chosen=dict(source=frequent(counts[0]),served=frequent(counts[1]),
                         selected=sorted(gains,key=lambda i:(-gains[i],i))[:4])
        self.cx=x.mean(0)
        self.sx=length(x)
        a=F.relu((x-self.cx)@self.proj)
        self.sr=length(a)
        self.w["random"]=fit(a/self.sr,target)
        self.w["linear"]=fit(x/self.sx,target)
        for m in SPARSE:
            self.w[m]=fit(sparse(ids,z,self.scale,self.chosen[m]),target)
        same=(source_ids[:,:,None]==ids[:,None,:]).any(2)
        return dict(n=len(x),covered=float(eig[-RANK:].sum()/eig.sum()),ids=self.chosen,
                    gains=gains,counts=counts,overlap=float(same.float().sum(1).mean()),
                    params={k:v.numel()+self.mean.numel()+self.basis.numel() for k,v in self.w.items()},
                    fixed_projection=self.proj.numel()*self.proj.element_size())

    def predict(self,mode,x,ids,z):
        if mode=="mean":
            return self.mean[None]
        if mode=="linear":
            inputs=x/self.sx
        elif mode=="random":
            inputs=F.relu((x-self.cx)@self.proj)/self.sr
        else:
            inputs=sparse(ids,z,self.scale,self.chosen[mode])
        return self.mean+(inputs@self.w[mode])@self.basis.T
