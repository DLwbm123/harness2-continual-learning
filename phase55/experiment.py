import torch
from notices import (records,groups,slots,style,render,parse,prompt,execute,directive,
                     DOMAINS,folder,HERE)
from core import Run,assign
from learning import offset
from freegen import generate


@torch.no_grad()
def main():
    run=Run(HERE)
    src=records()
    tasks=[]
    for group in groups(src):
        assert len(group)==4
        for v in (0,1):
            r=group[0]
            laws=slots(r,v)
            text=render(laws,style(r))
            tasks.append((group,v,[x[0] for x in laws],text))
    assert len(tasks)==768
    requests=[directive(g[0].domain,t) for g,v,n,t in tasks]
    outputs,run.info["generation"]=generate(run.model,requests,72)
    raw,assisted,rows=[],[],[]
    for (group,v,names,text),reply in zip(tasks,outputs,strict=True):
        domain=group[0].domain
        parsed=parse(domain,names,reply)
        actual=text if parsed is None else render(parsed,-1)
        for r in group:
            s=DOMAINS[domain]
            val=execute(r.site,s[2][r.status],s[3][r.tag],parsed)
            rows.append(dict(uid=r.uid,version=v,output=reply,program=val))
            raw.append(prompt(r,text))
            assisted.append(prompt(r,actual))
    w=torch.load(folder(54)/"state.pt",map_location="cuda",weights_only=True)["ordinary"]
    for mode,q in (("direct",raw),("normalized",assisted)):
        for prefix,adapter in (("fixed",None),("trained",offset(w,run.head))):
            a=prefix+"_"+mode
            block,z=run.collect(a,q,adapter)
            assign(rows,a,z)
            del block
    run.finish(rows)


if __name__=="__main__":
    main()
