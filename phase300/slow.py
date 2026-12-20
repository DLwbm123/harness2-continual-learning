"""Action-level version of the existing paired-logit ridge and R/P screen."""
from collections import Counter
import torch
from consolidate import Study
from fit import RIDGE

class History(Study):
    def __init__(self, rows, prior, step):
        assert RIDGE == .32
        # Identity is the one-based acquisition order. Hold out the last two in each block.
        ids = [v[0] for v in rows]
        counts = Counter(ids)
        assert set(ids)==set(range(1,7*step+1))
        self.candidates = [i for i in counts if i<=7*(step-1) and (i-1)%7<5]
        self.past = [i for i in counts if i<=7*(step-1) and (i-1)%7>=5]
        self.future = [7*step-1,7*step]
        current = list(range(7*step-6,7*step-1))
        self.steps = [current[:3],current[3:]]
        self.probes = set(self.past+self.future)
        assert len(self.candidates)==5*(step-1)
        self.empty = {0:prior}
        x = torch.stack([v[1] for v in rows]).double()
        y = torch.stack([v[2] for v in rows]).double()
        q = torch.tensor([1/counts[i] for i in ids],dtype=torch.float64)
        self.mats = {0:(x,y,q,ids)}
        self.plain = [self.empty]
        for g in self.steps:
            self.plain.append(self.advance(self.plain[-1],g))

    def consolidate(self):
        new = self.plain[-1][0]
        stats = dict(steps=self.steps, old_probes=self.past, new_probes=self.future,
                     unique=len(self.candidates), saved=[], directions=[], rows=len(self.mats[0][3]))
        if self.candidates:
            chosen, _ = self.rank()
            stats['saved'] = chosen
            residual = self.advance(self.empty,chosen)[0]-self.empty[0]
            u,s,v = torch.linalg.svd(residual,full_matrices=False)
            x,_,_,ids=self.mats[0]
            probe=x[[i for i,k in enumerate(ids) if k in self.future]]
            eligible=[]
            for i in range(min(2,len(s))):
                if s[i]<=1e-10: continue
                vec=(u[:,i:i+1]*s[i])@v[i:i+1]
                rec=self.test({0:self.empty[0]+vec})
                energy=float((probe@vec).square().mean())
                ok=energy>0 and rec['R']>=0. and rec['P']>1e-8
                rec.update(index=i+1,singular=float(s[i]),energy=energy,eligible=ok,used=False)
                stats['directions'].append(rec)
                if ok: eligible.append((rec,vec))
            if eligible:
                info,extra=max(eligible,key=lambda p:(p[0]['R']+p[0]['P'],p[0]['energy']))
                info['used']=True
                new=new+extra
        u,s,v=torch.linalg.svd(new,full_matrices=False)
        use=s>max(float(s[0])*1e-7,1e-10)
        left=(u[:,use]*s[use]).float().contiguous()
        right=v[use,:].float().contiguous()
        assert (new-left.double()@right.double()).abs().max()<1e-4
        stats.update(rank=int(use.sum()),norm=float(new.norm()))
        return new, (left,right), stats

def example(index,x,base,advised):
    # No utility or outcome labels. Same action and state, with/without prior traces.
    best,runner = base.topk(2).indices.tolist()
    teacher = int(advised.argmax())
    alt = teacher if teacher!=best else runner
    y=torch.zeros_like(base)
    d=advised-base
    y[best]=((d[best]-d[alt])/2).clamp(-2.8,2.8)
    y[alt]=-y[best]
    assert torch.isfinite(y).all() and torch.isfinite(x).all()
    return index,x.cpu(),y.cpu()
