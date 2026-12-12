from collections import Counter,defaultdict
from notices import records,groups,slots,style,parse,execute,render,prompt,DOMAINS,HERE
from analysislib import save_or_check,stats

ARMS=("fixed_direct","fixed_normalized","trained_direct","trained_normalized","program")
DIFF=(("trained_normalized","trained_direct"),("trained_normalized","fixed_normalized"),
      ("fixed_normalized","fixed_direct"),("program","trained_normalized"))


def score(rows,cost):
    assert [x["n"] for x in cost["parts"]]==[3072]*4
    xs=records()
    items=iter(rows)
    counts=Counter()
    affected=Counter()
    detail=defaultdict(Counter)
    table=[]
    for batch in groups(xs):
        views=[]
        for v in (0,1):
            g=[next(items) for _ in batch]
            r=batch[0]
            ref=slots(r,v)
            assert all(slots(x,v)==ref for x in batch)
            assert len(set(z["output"] for z in g))==1
            parsed=parse(r.domain,[s[0] for s in ref],g[0]["output"])
            c=Counter(n=1,valid=int(parsed is not None),all_ok=int(parsed==ref),
                office_ok=int(parsed is not None and parsed[r.order]==ref[r.order]))
            counts.update(c)
            detail[style(r)].update(c)
            seen=[]
            for z,x in zip(g,batch,strict=True):
                assert x.uid==z["uid"] and z["version"]==v
                gold=x.target(v)
                s=DOMAINS[x.domain]
                args=(x.site,s[2][x.status],s[3][x.tag])
                assert execute(*args,ref)==gold
                assert execute(*args,parsed)==z["program"]
                assert prompt(x,render(ref,-1))==x.describe(v,"plain")
                assert all(type(z[a]) is bool for a in ARMS[:-1])
                seen.append({a:z[a]==gold for a in ARMS})
                if c["office_ok"]:
                    affected.update(dict(total=1,wrong=int(z["trained_normalized"]!=gold)))
            views.append(seen)
        for x,v0,v1 in zip(batch,*views,strict=True):
            table.append(dict(site=x.site,stratum=(x.domain,x.new,style(x)),
                form=style(x),novel=x.new==2,change=x.target(0)!=x.target(1),
                **{a:v0[a] and v1[a] for a in ARMS}))
    assert next(items,None) is None and len(table)==1536
    assert counts["n"]==cost["generation"]["n"]==768
    t=dict(all=table,change=[x for x in table if x["change"]],same=[x for x in table if not x["change"]],
           unseen=[x for x in table if x["novel"]])
    for k in range(4):
        t["form"+str(k)]=[x for x in table if x["form"]==k]
    out={k:stats(g,ARMS,DIFF,550) for k,g in t.items()}
    gate={k:out[k]["diff"]["trained_normalized-trained_direct"][1]>limit
          for k,limit in (("all",0),("change",-.01),("same",-.01))}
    return dict(roles=counts,by_form=detail,conditional=affected,summary=out,passed=gate)


if __name__=="__main__":
    save_or_check(HERE,score)
