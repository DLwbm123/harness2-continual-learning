"""Prospective control for the hand-coded rule, with a constrained recovery on failures."""
from io328 import *
import devices
import string
from actor import Actor,make,decode,render,decide,send,SamplingParams
from engine import add
from duration import advance
from panel import strict
from search import offer
from advice import _track

def rescue(e,states,need,prompts):
    calls=[];requests=[];tables=[]
    for i in need:
        menu=states[i]['menu']
        table={}
        if not hasattr(e,'labels'):
            alphabet=string.ascii_uppercase
            candidates=list(alphabet)+[c+d for c in alphabet for d in alphabet]
            e.labels=[x for x in candidates if len(e.tokens(x))==1]
        labels=e.labels[:len(menu)]
        for j,cmd in zip(labels,menu,strict=True):
            tok=e.tokens(j)
            assert len(tok)==1 and tok[0] not in table
            table[tok[0]]=cmd
        assert len(table)==len(menu) and table
        body=prompts[i]
        marker='Based on all the information, first think step-by-step'
        assert marker in body
        tail=body[body.rindex('<|im_end|>'):]
        body=body.rsplit(marker,1)[0]+'Choose the letter code of one action. Return the code alone.\n'
        body+='\n'.join(f'{j}. {a}' for j,a in zip(labels,menu,strict=True))+'\nCode only.\n'+tail
        assert len(e.tokens(body))<20480
        calls.append(body)
        requests.append(SamplingParams(temperature=0.,max_tokens=1,allowed_token_ids=list(table)))
        tables.append(table)
    if not calls:return []
    outputs=e.generate(calls,requests,'r3')
    result=[]
    for y,m in zip(outputs,tables,strict=True):
        v=y.outputs[0]
        assert len(v.token_ids)==1 and v.token_ids[0] in m
        result.append(m[v.token_ids[0]])
    return result

def describe(s,steps):
    goal=s['goal']
    prefix='take '+goal.split()[2]+' '
    seen={cmd.split()[2] for z in steps for cmd in z['menu'] if cmd.startswith(prefix)}
    taken={z['act'].split()[2] for z in steps if z['act'].startswith(prefix)}
    return dict(strict(goal,steps),see1=int(bool(seen)),see2=int(len(seen)>=2),
                take1=int(bool(taken)),take2=int(len(taken)>=2),n=len(steps))

def batch(e,items,k):
    policy=read('timer.json') if k=='J' else None
    weights=read('utility.json') if k!='B' else None
    pattern=read('form.json')
    ss=make(e,items)
    for s in ss:s.update(fixes=[],notes=[],hints=0,held=0)
    counts=[0,0]
    e.cost=[0,0]
    for t in range(24):
        live=[i for i,s in enumerate(ss) if not s['end']]
        if not live:break
        plans=decide(e,ss,live,'L' if k=='J' else 'U',counts) if k in ('J','H') else ['']*len(live)
        req=[]
        prompts={}
        for i,draft in zip(live,plans,strict=True):
            s=ss[i]
            fields=s['goal'].split()
            obj,dest=fields[2],fields[-1].rstrip('.')
            holding=_track(s['steps'],s['menu'])[2].startswith(obj+' ')
            s['held']+=int(holding)
            if k=='J':plan=advance(s,draft,policy)
            elif k=='T' and holding:plan=pattern.format(obj,dest)
            elif k=='H' and holding:plan=draft
            else:plan=''
            s['notes'].append(plan)
            p=render(e.spec,s['obs'],[z['act'] for z in s['steps']],plan or s['goal'],s['menu'])
            seed=12840000+s['q']*10000+s['rep']*100+t*4
            if weights:
                hint,_=offer(s,weights,seed+3)
                if hint:
                    assert hint in s['menu']
                    s['hints']+=1
                    p=add(p,f"One possible next step is '{hint}'. Check whether it fits the current situation.")
            prompts[i]=p
            req.append((s,p,seed,False))
        acts=[None]*len(ss)
        for i,y in zip(live,decode(e,'r3',req),strict=True):
            if y:acts[i]=y[0]
        need=[i for i in live if acts[i] is None]
        for i,cmd in zip(need,rescue(e,ss,need,prompts),strict=True):
            ss[i]['fixes'].append(t)
            acts[i]=cmd
        send(e,ss,acts)
        if (t+1)%8==0:log('turn',k,t+1,e.cost)
    rows=[]
    for s in ss:
        n=s['fixes'][0] if s['fixes'] else len(s['steps'])
        summary=dict(q=s['q'],rep=s['rep'],repairs=len(s['fixes']),active=sum(bool(z) for z in s['notes']),
                     hints=s['hints'],held=s['held'],original=describe(s,s['steps'][:n]),fixed=describe(s,s['steps']))
        rows.append(dict(summary=summary,steps=s['steps'],fixes=s['fixes'],notes=s['notes'],goal=s['goal']))
    return dict(rows=rows,planner=counts,solver=e.cost)

def main():
    assert Path('sealed').exists()
    items=[dict(id=x,q=q,rep=r) for q,x in enumerate(read('parts.json')['dev']) for r in range(3)]
    assert len(items)==27
    e=Actor()
    try:
        for k in 'JTHB':
            if out(k).exists():continue
            packs=[]
            for j in range(0,len(items),8):
                path=out(k+str(j))
                if not path.exists():save(path,batch(e,items[j:j+8],k))
                packs.append(read(path))
                log('checked',k,j+len(packs[-1]['rows']),packs[-1]['solver'])
            save(out(k),dict(rows=[x['summary'] for y in packs for x in y['rows']],
                            **{name:[sum(p[name][i] for p in packs) for i in (0,1)] for name in ('solver','planner')}))
    finally:e.sim.close()

if __name__=='__main__':main()
