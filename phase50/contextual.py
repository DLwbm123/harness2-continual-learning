"""Pool final-layer inputs on the native expert lanes, only over abstract token spans."""
from pathlib import Path
import sys
import torch
from torch import nn
from operators import features,batched,BLOCKS,pack

HERE=Path(__file__).resolve().parent
ROOT=HERE.parent
sys.path.insert(0,str(ROOT/("phase47" if (ROOT/"phase47").exists() else "trial47")))
from selection import Runtime,ops,phase,Offset,Bank,data,map_to_offset,tensor_bytes,CAP
from protect import head_parts


def prepare(syntax,r,op):
    prefix=ops.QUESTIONS[op]+ops.SUFFIX
    text=r["text"][:1400]
    while text:
        prompt=prefix+text
        messages=[dict(role="user",content=prompt)]
        ids=syntax.apply_chat_template(messages,tokenize=True,add_generation_prompt=True)
        if len(ids)<768:
            break
        text=text[:-64]
    assert text
    tok=syntax.original
    rendered=tok.apply_chat_template(messages,tokenize=False,add_generation_prompt=True)
    assert rendered.count(prompt)==1
    left=rendered.index(prompt)+len(prefix)
    right=left+len(text)
    enc=tok(rendered,add_special_tokens=False,return_offsets_mapping=True)
    assert enc["input_ids"]+syntax.suffix==ids
    inside=[j for j,(a,b) in enumerate(enc["offset_mapping"]) if a<right and b>left]
    assert inside and inside==list(range(inside[0],inside[-1]+1))
    return prompt,(inside[0],inside[-1]+1,len(ids))


class Installed(Offset):
    def __init__(self,mode,weights,head,selected):
        nn.Module.__init__(self)
        self.mode=mode
        self.coefs=pack(weights)
        self.b=head_parts(head)[1]
        self.selected=selected
        self.aux=None
        self.used=0
        assert set(self.coefs)==set(BLOCKS[mode])
        assert all(t.shape[0]==3 for t in self.coefs.values())

    def forward(self,ids,z,h):
        first=self.used
        self.used+=len(ids)
        chosen=self.selected[first:self.used]
        assert len(chosen)==len(h)
        vals={"h":h}
        if self.mode!="shared":
            assert self.aux is not None
            vals.update(self.aux)
            self.aux=None
        change=batched(vals,self.coefs,chosen)
        return change[:,None]*self.b[None,:]


class SpanRuntime(Runtime):
    def windows_for(self,windows,train):
        self.windows=windows
        self.cursor=0
        self.captured={} if train else None
        self.coverage=set()

    def take(self):
        assert self.cursor==len(self.windows)
        result=self.captured
        self.captured=None
        self.windows=None
        return result

    def on_router(self,layer,args,output):
        super().on_router(layer,args,output)
        if getattr(self,"windows",None) is None:
            return
        training=self.captured is not None
        if not training:
            assert isinstance(self.adapter,Installed)
        need=("m","mass","active","rolled") if training else BLOCKS[self.adapter.mode]
        num=len(self.ends)
        starts=self.runner.query_start_loc.np[:num+1].tolist()
        assert starts[0]==0
        current=self.windows[self.cursor:self.cursor+num]
        assert len(current)==num
        x=args[0][:starts[-1]].contiguous()
        assert x.shape==(starts[-1],2048)
        if training or self.adapter.mode!="pool":
            coeff,ids,_=self.topk(x,output[0][:starts[-1]].contiguous(),8,True)
            assert torch.equal(ids[self.ends].long(),self.ids)
            g=torch.zeros((len(x),128),device=x.device)
            g.scatter_(1,ids.long(),coeff.float())
            assert (g.sum(1)-1).abs().max()<.002
        else:
            g=x[:,:1]
        pooled=[]
        for j,(lo,hi,n) in enumerate(current):
            assert 0<=lo<hi<n and starts[j+1]-starts[j]==n
            region=slice(starts[j]+lo,starts[j]+hi)
            pooled.append(features(x[region],g[region],need))
            if training:
                self.coverage.update(ids[region].unique().tolist())
        blocks=pack(pooled)
        if training:
            for k,t in blocks.items():
                if k not in self.captured:
                    self.captured[k]=t.new_empty(len(self.windows),t.shape[-1])
                self.captured[k][self.cursor:self.cursor+num]=t
        else:
            assert self.adapter.aux is None
            self.adapter.aux=blocks
        self.cursor+=num
