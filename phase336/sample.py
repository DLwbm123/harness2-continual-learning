"""Start at the original goal. A suggestion does not select the action."""
from io328 import *
import devices
from actor import Actor,make,send,decode,render,decide
from engine import add
from duration import advance
from panel import strict
from search import offer
from collections import Counter

def batch(e,items,arm):
    ss=make(e,items)
    e.cost=[0,0]
    counts=[0,0]
    policy=read('timer.json') if arm in 'RJ' else None
    weights=read('utility.json') if arm in 'PJ' else None
    for s in ss:s.update(notes=[],suggestions=[],hints=Counter(),followed=Counter())
    for t in range(24):
        live=[i for i,s in enumerate(ss) if not (s['invalid'] or s['end'])]
        if not live:break
        drafts=decide(e,ss,live,'L' if policy else 'U',counts)
        req=[]
        for i,draft in zip(live,drafts,strict=True):
            s=ss[i]
            plan=advance(s,draft,policy) if policy else draft
            s['notes'].append(plan)
            raw=render(e.spec,s['obs'],[v['act'] for v in s['steps']],plan or s['goal'],s['menu'])
            seed=11840000+s['q']*10000+s['rep']*100+t*4
            hint,kind=offer(s,weights,seed+3) if arm!='U' else ('','')
            if hint:
                assert hint in s['menu']
                raw=add(raw,f"One possible next step is '{hint}'. Check whether it fits the current situation.")
                s['hints'][kind]+=1
            s['suggestions'].append((hint,kind))
            req.append((s,raw,seed,False))
        acts=[None]*len(ss)
        for i,v in zip(live,decode(e,'r3',req),strict=True):
            s=ss[i]
            if not v:s['invalid']=True
            else:
                acts[i]=v[0]
                a,kind=s['suggestions'][-1]
                if v[0]==a:s['followed'][kind]+=1
        send(e,ss,acts)
        if (t+1)%8==0:log('turn',arm,t+1,e.cost)
    rows=[]
    for s in ss:
        steps=s['steps']
        obj=s['goal'].split()[2]
        targets=lambda m:{x.split()[2] for x in m if x.startswith('take '+obj+' ')}
        visible=set()
        for z in steps:visible.update(targets(z['menu']))
        if not s['end']:visible.update(targets(s['menu']))
        ids=targets([z['act'] for z in steps])
        row=dict(strict(s['goal'],steps),q=s['q'],rep=s['rep'],n=len(steps),invalid=s['invalid'],
                 see1=int(bool(visible)),see2=int(len(visible)>=2),take1=int(bool(ids)),take2=int(len(ids)>=2),
                 hints=s['hints'],followed=s['followed'],changed=sum(bool(z) for z in s['notes']))
        rows.append(dict(summary=row,steps=steps,goal=s['goal'],notes=s['notes'],suggestions=s['suggestions']))
    return dict(rows=rows,planner=counts,solver=e.cost)

def main():
    assert Path('sealed').exists()
    items=[dict(id=x,q=q,rep=r) for q,x in enumerate(read('parts.json')['dev']) for r in range(2)]
    e=Actor()
    try:
        for arm in 'URPJ':
            if out(arm).exists():continue
            chunks=[]
            for j in range(0,len(items),8):
                file=out(arm+str(j))
                if not file.exists():save(file,batch(e,items[j:j+8],arm))
                chunks.append(read(file))
                log('checked',arm,j+len(chunks[-1]['rows']),chunks[-1]['planner'],chunks[-1]['solver'])
            save(out(arm),dict(rows=[x['summary'] for c in chunks for x in c['rows']],
                               **{k:[sum(c[k][i] for c in chunks) for i in (0,1)] for k in ('planner','solver')}))
    finally:e.sim.close()

if __name__=='__main__':main()
