"""Buy a long view once. Only past receipts inform the decision to deliver it."""
from plan85 import HERE,SEEDS,PLANS,world,stage,stream,quotas,Thresholds
from online import (Job,stamp,assign,ALPHABET,BANK,Policy,menu,bank_menu,prompt,brief,passage,root,solve)
import torch
import torch.nn.functional as F
import json
import time


def texts(w):
    bank=w=="bank"
    d=json.loads((stage(58 if bank else 69)/"inputs.json").read_text())
    fields=(bank_menu if bank else menu)(d["terms"])
    return fields,[r["text"] for b in d["train"] for r in b]


class Initial:
    def __init__(self):
        self.x=[]
        self.y=[]
        self.short=None

    def learn(self,sample,x,feedback):
        start=stamp(x)
        table=torch.tensor(feedback["table"],device=x.device)
        fit=torch.tensor(feedback["receipts"],device=x.device)[:,None]==table[None]
        if not self.x:
            prior=sample["v"]
        else:
            assert sample is None
            prior=x@self.start
        chosen=prior.masked_fill(~fit,-torch.inf).argmax(1)
        self.x.append(x)
        self.y.append(chosen)
        data=torch.cat(self.x)
        self.short=solve(data,F.one_hot(torch.cat(self.y),len(table)),root(data))
        if len(self.x)==1:
            self.start=self.short
        return dict(learn=stamp(x)-start,archive=sum(z.numel()*z.element_size() for z in self.x+self.y),
                    params=2*self.short.numel(),retained=len(self.x[0]))


def margin(state,w):
    pair=(state["x"]@w).topk(2,dim=1).values
    return pair[:,0]-pair[:,1]


def act(job,scenario,state,judge,long,short,n):
    x=passage(job,scenario+"_short",short,state.short)
    tic=stamp(job.u)
    gaps=margin(x,state.short)
    pick=gaps.argsort(stable=True)[:n].sort().values
    qs=[long[i] for i in pick.tolist()]
    select=stamp(job.u)-tic
    packet=passage(job,scenario+"_extra",qs,state.long)
    start=stamp(job.u)
    trace=[[j,None,g,None] for j,g in zip(x["words"],gaps.tolist(),strict=True)]
    for i,q,b in zip(pick.tolist(),packet["words"],margin(packet,state.long).tolist(),strict=True):
        trace[i][1]=q
        trace[i][3]=b
    deliver,info=judge.select(trace,"learned")
    info.update(select=select,decide=stamp(job.u)-start)
    return dict(small=x,packet=packet,pick=pick,trace=trace,deliver=deliver,info=info)


def serve(job,models,judges,tag,t,cap,long,short):
    n=len(long)
    all_ids=torch.arange(n,device=job.u.device)
    if not t:
        common=passage(job,tag+"_short",short,None)
        full=passage(job,tag+"_all",long,None)
        small=common
        states={m:dict(small=common,packet=full,pick=all_ids,
                trace=[[s,y,None,None] for s,y in zip(common["words"],full["words"],strict=True)],
                deliver=full["words"],info={}) for m in PLANS}
        early=full["words"]
    else:
        states={m:act(job,tag+"_"+m,models[m],judges[m],long,short,cap[m][t]) for m in PLANS}
        small=passage(job,tag+"_initial",short,models["initial"].short)
        early=small["words"]
        full=passage(job,tag+"_all",long,models["all"].long)
    rows=[[y,z,*[states[m]["trace"][i]+[states[m]["deliver"][i]] for m in PLANS]]
          for i,(y,z) in enumerate(zip(full["words"],early,strict=True))]
    def update(feedback):
        info={"all":models["all"].learn(t,full,None,all_ids,feedback),
               "initial":models["initial"].learn(full if not t else None,small["x"],feedback)}
        for m,d in states.items():
            learn=models[m].learn(t,d["packet"],d["small"]["x"],d["pick"],feedback)
            if t:
                start=time.monotonic()
                judges[m].add(d["trace"],feedback)
                d["info"]["observe"]=time.monotonic()-start
            info[m]=dict(**learn,control=d["info"])
        return info
    return rows,update


@torch.no_grad()
def main():
    signals=json.loads((HERE/"inputs.json").read_text())
    job=Job(HERE,ALPHABET)
    job.cost.update(steps=[])
    log=[]
    for seed,book in zip(SEEDS,signals,strict=True):
        w=world(seed)
        assign(job,BANK if w=="bank" else ALPHABET)
        head,requests=texts(w)
        models=dict(flat=Policy("single"),front=Policy("single"),all=Policy("all"),initial=Initial())
        rules={m:Thresholds() for m in PLANS}
        groups=stream(seed)
        limits=quotas(groups)
        steps=[]
        for t,ids in enumerate(groups):
            long=[prompt(head,requests[i]) for i in ids]
            short=[brief(requests[i]) for i in ids]
            rows,after=serve(job,models,rules,f"{seed}_{t}",t,limits,long,short)
            log.extend([seed,t,i,*v] for i,v in zip(ids,rows,strict=True))
            steps.append(after(book[t]))
            del after
            print("observed",seed,t,len(ids),round(time.monotonic()-job.start,1),flush=True)
        job.cost["steps"].append(steps)
        del models
    job.end(log)


if __name__=="__main__":
    main()
