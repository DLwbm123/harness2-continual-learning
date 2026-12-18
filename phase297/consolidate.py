"""Trajectory-level R/P selection, sequential paired fits, and singular direction tests."""
from collections import Counter
import math
import numpy as np
import torch
from fit import fit, RIDGE
from schedule import values


class Study:
    def __init__(self,rows,tree):
        assert RIDGE==.32
        self.tree=tree
        self.rows=rows
        old,new=([*dict.fromkeys(r['id'] for r in rows if r['group']==g)] for g in ('simple','complex'))
        assert len(old)>=4 and len(new)>=4 and set(old).isdisjoint(new)
        self.candidates=old[:-2]
        self.past=old[-2:]
        self.future=new[-2:]
        middle=math.ceil((len(new)-2)/2)
        self.steps=[new[:middle], new[middle:-2]]
        self.probes=set(self.past+self.future)
        assert all(self.steps) and self.probes.isdisjoint(self.candidates+sum(self.steps,[]))
        self.dim=rows[0]['x'].numel()
        counts=Counter(r['id'] for r in rows)
        self.mats={}
        for pre,tokens in tree.items():
            data=[r for r in rows if r['prefix']==pre]
            if data:
                x=torch.stack([r['x'].double() for r in data])
                y=torch.stack([r['y'].double() for r in data])
                q=torch.tensor([1./counts[r['id']] for r in data],dtype=torch.float64)
                assert y.shape[1]==len(tokens) and len(y)==len(x)
                self.mats[pre]=(x,y,q,[r['id'] for r in data])
        self.empty={p:torch.zeros((self.dim,len(tree[p])),dtype=torch.float64) for p in self.mats}
        self.plain=[self.empty]
        for group in self.steps:
            self.plain.append(self.advance(self.plain[-1],group))

    def advance(self,prior,group):
        assert not self.probes.intersection(group)
        result={}
        for p,(x,y,q,ids) in self.mats.items():
            pick=[i for i,k in enumerate(ids) if k in group]
            # Reuse the original minimum-change ridge update, including the residual against the prior.
            result[p]=fit(x[pick],y[pick],q[pick],prior[p])
        return result

    def score(self,state,probes):
        assert set(probes)<=self.probes
        value=0.
        for p,(x,y,q,ids) in self.mats.items():
            pick=[i for i,k in enumerate(ids) if k in probes]
            if pick:
                predicted=(x[pick]@state[p]).clamp(-2.8,2.8)
                value-=float(((predicted-y[pick]).square().mean(1)*q[pick]).sum())
        return value/len(probes)

    def test(self,trial):
        before,after=[],[]
        for j,group in enumerate(self.steps):
            before.append(self.score(trial,self.future)-self.score(self.plain[j],self.future))
            trial=self.advance(trial,group)
            after.append(self.score(trial,self.future)-self.score(self.plain[j+1],self.future))
        r=self.score(trial,self.past)-self.score(self.plain[-1],self.past)
        p=float((np.array(after)-np.maximum(before,0.)).mean())
        return dict(R=r,P=p,before=before,after=after)

    def rank(self):
        metrics=[self.test(self.advance(self.empty,[key])) for key in self.candidates]
        a=np.array([r['R'] for r in metrics])[None,:]
        change=np.stack([np.array([r[when] for r in metrics]).T for when in ('before','after')])
        ranks=values(a,change)['joint']
        assert np.isfinite(ranks).all()
        chosen=np.argsort(-ranks,kind='stable')[:math.ceil(len(metrics)/4)]
        for j,rec in enumerate(metrics):
            rec['rank_sum']=float(ranks[j])
            rec['used']=bool(j in chosen)
        return [self.candidates[j] for j in chosen],metrics

    def screen(self,selected):
        # At the common initial state the teacher increment is the old-only fitted matrix.
        old=self.advance(self.empty,selected)
        installed=dict(self.plain[-1])
        directions=[]
        for index,(p,w) in enumerate(old.items()):
            if not w.count_nonzero():
                continue
            u,s,v=torch.linalg.svd(w,full_matrices=False)
            x,y,q,ids=self.mats[p]
            probe=[i for i,k in enumerate(ids) if k in self.future]
            keep=[]
            for n in range(min(2,len(s))):
                if float(s[n])<=1e-10:
                    continue
                vec=(u[:,n:n+1]*s[n])@v[n:n+1]
                shadow=dict(self.empty)
                shadow[p]=vec
                energy=float((x[probe]@vec).square().mean()) if probe else 0.
                row=self.test(shadow)
                ok=energy>0 and row['R']>=0 and row['P']>1e-8
                row.update(node=index,number=n+1,singular=float(s[n]),energy=energy,eligible=ok,used=False)
                directions.append(row)
                if ok:
                    keep.append((row,vec))
            if keep:
                row,vec=max(keep,key=lambda t:(t[0]['R']+t[0]['P'],t[0]['energy']))
                row['used']=True
                installed[p]=installed[p]+vec
        return installed,directions

    def solve(self):
        selected,values_by_row=self.rank()
        installed,directions=self.screen(selected)
        weights={}
        max_error=0.
        for pre,w in installed.items():
            if not w.count_nonzero():
                continue
            u,s,v=torch.linalg.svd(w,full_matrices=False)
            choose=s>max(float(s[0])*1e-7,1e-10)
            if not choose.any():
                continue
            left=(u[:,choose]*s[choose]).float().contiguous()
            right=v[choose].float().contiguous()
            max_error=max(max_error,float((w-left.double()@right.double()).abs().max()))
            weights[pre]=(self.tree[pre],left,right)
        assert max_error<.0001
        states={'empty':self.empty,'current':self.plain[-1],'installed':installed}
        summary=dict(ridge=RIDGE,dim=self.dim,fit_candidates=len(self.candidates),selected=len(selected),
                     complex_batches=list(map(len,self.steps)),probe_cases=[len(self.past),len(self.future)],
                     positions=len(self.rows),teacher_top_changes=sum(x['preferred_changed'] for x in self.rows),
                     directions=directions,candidates=values_by_row,groups=len(weights),
                     ranks=[int(v[1].shape[1]) for v in weights.values()],
                     parameters=sum(l.numel()+r.numel() for _,l,r in weights.values()),
                     reconstruction_max=max_error,accepted=sum(r['used'] for r in directions),
                     old_delta_norm=math.sqrt(sum(float((installed[p]-w).square().sum())
                                               for p,w in self.plain[-1].items())),
                     scores={name:[self.score(w,self.past),self.score(w,self.future)] for name,w in states.items()})
        return weights,selected,summary
