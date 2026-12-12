"""Independent query selectors, delayed observations, and receipt-based revision."""
from setup74 import POLICIES,SAME,ARMS,stage
from counterfactual import program,target
from acquire import Archive,Bank,reconstruct,support
from geometry import solve,root,fit_short,onehot
import torch


class Access(Archive):
    def issue(self,ids,selection):
        assert set(selection)==set(POLICIES)
        result={}
        for a,i in selection.items():
            index=ids[i]
            assert len(index)==len(torch.unique(index))
            result[a]={k:data[index] for k,data in self._long.items()}
        return result


def fits(bank,x,mask,factor,observed,p):
    # The second short fit always includes the paid targets and the compatible
    # hard labels inferred for records that did not get a long prompt.
    long=solve(bank.x,p,root(bank.x))
    if observed.all():
        return long,solve(x,p,factor)
    anchor=solve(x[observed],p,root(x[observed]))
    substitute=(x@anchor).masked_fill(~mask,-torch.inf).argmax(1)
    y=onehot(substitute)
    y[observed]=p.float()
    return long,solve(x,y,factor)


class Loop:
    def __init__(self,seed,device):
        self.seed=seed
        self.past={a:Bank() for a in POLICIES}
        self.observed={a:torch.empty(0,device=device,dtype=torch.bool) for a in POLICIES}
        self.tables=[]
        self.receipts=[]
        self.steps=[]
        self.requests=[]
        self.masks=[]
        self.weights={}

    def before(self,t,ids,archive):
        assert t==len(self.tables)
        x=archive.short[ids]
        self.requests.append(x)
        selected={}
        for a in POLICIES:
            if t==0 or a=="all":
                h=torch.arange(len(ids),device=x.device)
            else:
                scores=(x@self.weights[a][1]).topk(2,dim=1).values
                h=(scores[:,0]-scores[:,1]).argsort(stable=True)[:len(ids)//5].sort().values
            selected[a]=h
        packet=archive.issue(ids,selected)
        flags=torch.zeros_like(ids)
        out=[]
        for i,a in enumerate(ARMS):
            source=a if a in POLICIES else "joint"
            deal=selected[source]
            b=packet[source]
            flags[deal]|=1<<i
            if not t:
                z=b["y"]
            else:
                long,short=self.weights[a]
                z=(x@short).argmax(1)
                z[deal]=(b["x"]@long).argmax(1)
            out.append(z)
        self.selected,self.packet=selected,packet
        return torch.stack([flags,*out],1)

    def after(self,t,feedback):
        assert set(feedback)=={"table","receipts"}
        x=torch.cat(self.requests)
        self.tables.append(torch.tensor(feedback["table"],device=x.device))
        obs=torch.tensor(feedback["receipts"],device=x.device)
        self.receipts.append(obs)
        self.steps.append(torch.full_like(obs,t))
        self.masks.append(support(feedback["receipts"],feedback["table"],x.device))
        mask=torch.cat(self.masks)
        assert len(mask)==len(x)
        factor=root(x)
        log={}
        for a in POLICIES:
            pick=self.selected[a]
            bank=self.past[a]
            b=self.packet[a]
            bank.add(b["x"],self.masks[-1][pick],b["v"])
            used=torch.zeros_like(obs,dtype=torch.bool)
            used[pick]=True
            used=self.observed[a]=torch.cat([self.observed[a],used])
            base=bank.winner
            if a=="original":
                self.weights[a]=fits(bank,x,mask,factor,used,onehot(base))
                continue
            proposal=reconstruct(bank,t)[0]
            if a=="soft":
                long=solve(bank.x,onehot(proposal),root(bank.x))
                student,_=fit_short(x,mask,factor,used,proposal)
                self.weights[a]=(long,student)
            elif a!="joint":
                self.weights[a]=fits(bank,x,mask,factor,used,onehot(proposal))
            else:
                ids,weights,meta=program(x[used],x[~used],base,proposal,
                               torch.cat(self.steps)[~used],torch.stack(self.tables),
                               torch.cat(self.receipts)[~used],77,11,100*self.seed+t)
                for k,w in weights.items():
                    y=target(base,proposal,ids,w,77)
                    self.weights[k]=fits(bank,x,mask,factor,used,y)
                dest=torch.where(used)[0][ids]
                moves=torch.stack([dest,base[ids],proposal[ids]],1).tolist()
                changes=[m+[z] for m,z in zip(moves,weights["joint"].tolist(),strict=True)]
                log=dict(changes=changes,detail=meta,observed=int(used.sum()))
        self.packet=self.selected=None
        assert set(self.weights)==set(ARMS)
        return log
