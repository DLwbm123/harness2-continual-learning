"""One short feature stream, distinct long-view permissions and parameter state per policy."""
from scheme import stage,SEEDS,POLICIES,ABLATE,ARMS,budget,draw
from geometry import (simplex,uncertainty,root,influence,onehot,readout,solve,fit_short)
import sys
import torch
import torch.nn.functional as F
sys.path.insert(0,str(stage(64)))
from transfer import (read,cached_block,Job,Direct,ALPHABET,prompt,brief,initial_scores,Bank,support,reconstruct)
from catalog import menu


class Archive:
    """Physical accesses are simulated from frozen prefill records, not timed as new queries."""
    def __init__(self,device):
        a=[read(stage(64),t,device)["x"] for t in range(7)]
        self.short=torch.cat(a)
        cache={k:[] for k in ("x","v","y")}
        for t in range(7):
            b=cached_block(stage(60),t,device)
            assert len(a[t])==len(b["x"])
            for k in cache:
                cache[k].append(b[k])
            del b
        self._long={k:torch.cat(v) for k,v in cache.items()}
        assert self.short.shape==self._long["x"].shape==(9048,2048)

    def issue(self,ids,picks):
        # Choices for ALL policies are immutable before even the all-access control reads a row.
        assert set(picks)==set(ARMS)
        responses={}
        for a in POLICIES:
            j=ids[picks[a]]
            assert len(j.unique())==len(j)
            responses[a]={k:v.index_select(0,j) for k,v in self._long.items()}
        for a in ABLATE:
            assert torch.equal(picks[a],picks["projected"])
            responses[a]=responses["projected"]
        return responses


def select(name,seed,t,score,table,impact):
    n=len(score)
    limit=budget(n,t,name)
    index=torch.arange(n,device=score.device)
    if limit==n:
        return index
    if name=="random":
        return index.new_tensor(draw(n,t,seed))
    best=score.topk(2,dim=1).values
    gap=best[:,0]-best[:,1]
    ranking=gap.argsort(stable=True)
    if name=="margin":
        return ranking[:limit].sort().values
    total,left=uncertainty(score,table)
    criterion={"global":total*impact,"residual":left,"projected":left*impact}[name]
    first=ranking[:limit//2]
    criterion=criterion.clone()
    criterion[first]=-torch.inf
    second=criterion.argsort(descending=True,stable=True)[:limit-len(first)]
    return torch.cat([first,second]).sort().values


class View:
    def __init__(self,name,device):
        self.name=name
        self.bank=Bank()
        self.observed=torch.empty(0,dtype=torch.bool,device=device)
        self.labels=torch.empty(0,dtype=torch.long,device=device)
        self.w=self.teacher=None

    def predict(self,short,selected,packet):
        if self.w is None:
            assert len(short)==len(selected)
            return packet["y"],packet["y"]
        p=short.argmax(1)
        mixed=p.clone()
        mixed[selected]=(packet["x"]@self.teacher).argmax(1)
        return p,mixed

    def accept(self,t,packet,picks,mask):
        flags=torch.zeros(len(mask),device=mask.device,dtype=torch.bool)
        flags[picks]=True
        self.observed=torch.cat([self.observed,flags])
        self.bank.add(packet["x"],mask[picks],packet["v"])
        latest=reconstruct(self.bank,t)[0]
        old=len(self.labels)
        changes=int((latest[:old]!=self.labels).sum())
        self.labels=latest
        assert self.bank.mask.gather(1,latest[:,None]).all()
        return changes

    def labels_for_export(self):
        y=self.observed.new_full((len(self.observed),),-1,dtype=torch.long)
        y[self.observed]=self.labels
        return y


class Cycle:
    def __init__(self,device,seed):
        self.seed=seed
        self.views={a:View(a,device) for a in ARMS}
        self.x=torch.empty((0,2048),device=device)
        self.ok=torch.empty((0,77),device=device,dtype=torch.bool)

    def request(self,archive,t,ids,table):
        x=archive.short[ids]
        self.x=torch.cat([self.x,x])
        self.factor=root(self.x)
        imp=influence(x,self.factor)
        device=self.x.device
        code=torch.tensor(table,device=device)
        score={a:x@v.w if t else x.new_zeros((len(x),77)) for a,v in self.views.items()}
        chosen={a:select(a,self.seed,t,score[a],code,imp) for a in POLICIES}
        for a in ABLATE:
            chosen[a]=chosen["projected"]
        packets=archive.issue(ids,chosen)
        logs=[]
        for a,v in self.views.items():
            i=chosen[a]
            assert len(i)==budget(len(x),t,a)
            pre,post=v.predict(score[a],i,packets[a])
            used=torch.zeros(len(ids),dtype=torch.long,device=device)
            used[i]=1
            logs.append(torch.stack([pre,post,used],1))
        # All predictions are determined at this point.
        self.packets,self.chosen=packets,chosen
        return torch.stack(logs,1)

    def consolidate(self,t,queue,table):
        mask=support(queue,table,self.x.device)
        self.ok=torch.cat([self.ok,mask])
        assert len(self.ok)==len(self.x)
        info={}
        for a,v in self.views.items():
            selected=self.chosen[a]
            if a in ABLATE:
                parent=self.views["projected"]
                v.observed=parent.observed
                v.bank=parent.bank
                if a=="fixed":
                    v.labels=torch.cat([v.labels,parent.labels[-len(selected):]])
                    changes=0
                else:
                    v.labels=parent.labels
                    changes=info["projected"]["changes"]
            else:
                changes=v.accept(t,self.packets[a],selected,mask)
            obs=v.observed
            if a in ("anchor","hard"):
                v.teacher=self.views["projected"].teacher
            else:
                z=v.bank.x
                v.teacher=solve(z,onehot(v.labels),root(z))
            warm=self.views["anchor"].w if a=="hard" else None
            v.w,loss=fit_short(self.x,self.ok,self.factor,obs,v.labels,initial=warm,
                               variant=a if a in ABLATE else "projected")
            assert torch.isfinite(v.w).all() and len(v.labels)==int(obs.sum())
            info[a]=dict(n=len(selected),seen=len(v.labels),changes=changes,loss=loss)
        self.packets=self.chosen=None
        return info
