"""Mine first actions at observed progress events. No environmental labels."""
from records import source,credit,histrow
from random import Random
from collections import Counter,defaultdict

def sequence(e):
    hist=[];prev=0;seen=set()
    events=[];levels=[]
    for i,s in enumerate(e['steps']):
        if not s['valid']:break
        now=credit(e['goal'],hist)
        if now in (1,2,3)and prev<now and now not in seen:
            events.append((i,now,s['act']))
            seen.add(now)
        hist.append(s['act']);prev=now;levels.append(credit(e['goal'],hist))
    return events,levels
def span(levels,i,level,cap=6):
    for t,v in enumerate(levels[i:i+cap]):
        if v<level:break
        if v>level:return t+1
    return 0
def library(items):
    options=defaultdict(lambda:defaultdict(Counter))
    for k,r,e in items:
        ev,lv=sequence(e)
        for i,v,a in ev:
            h=span(lv,i,v)
            opts=options[e['q'],v][a]
            opts['obs']+=1
            if h:opts['valid']+=1;opts['weight']+=1/h
    return options
def best(choices,menu):
    def value(a):
        x=choices[a]
        return x['weight'],x['valid'],x['obs'],a
    return max((a for a,x in choices.items()if a in menu and x['valid']),key=value,default=None)

def nodes(ep,lib):
    if ep['unaligned']:return []
    ev,lv=sequence(ep);result=[]
    for i,j,a in ev:
        if i>10:continue
        v=ep['steps'][i]
        u=best(lib[ep['q'],j],v['menu'])
        if u is None or u==a:continue
        assert all(z['valid']for z in ep['steps'][:i+1])
        assert a in v['menu']
        row=ep['rows'][i]
        assert not row['m']
        result.append(dict(i=i,stage=j,proposed=u,original=a,menu=v['menu'],row=row))
    return result

def branches(words,proposal,eos):
    assert len(set(map(tuple,words)))==len(words) and proposal in words
    assert all(eos not in v for v in words)
    children=[]
    path=proposal+[eos]
    available=[v+[eos]for v in words]
    for j,desired in enumerate(path):
        options={v[j]for v in available}
        assert desired in options
        if len(options)>1:children.append([j,[desired]+sorted(options-{desired})])
        available=[v for v in available if v[j]==desired]
    assert available==[path] and children
    return children

def extract(episodes,ev,tok,eos):
    choices=library(ev)
    encode=lambda x:tok.encode(x,add_special_tokens=False).ids
    count=Counter();found={}
    vocabulary={}
    def tokens(cmd):
        if cmd not in vocabulary:
            ids=encode(' '+cmd)
            assert encode('Action: '+cmd)==encode('Action:')+ids and ids
            vocabulary[cmd]=ids
        return vocabulary[cmd]
    assert len(episodes)==144
    for n,e in enumerate(episodes):
        assert e['f']==4 and not e['trigger']and not any(z['m']for z in e['rows'])
        count.update(dict(actions=e['n'],tokens=e['tokens'],unaligned=int(e['unaligned']>0)))
        for z in nodes(e,choices):
            count['conflicts']+=1
            i=z['i'];a=z['original'];u=z['proposed'];row=z['row']
            y=row['y'];ids=tokens(a)
            if y[-len(ids):]!=ids or not tok.decode(y[:-len(ids)],skip_special_tokens=False).endswith('Action:'):
                count['skip']+=1;continue
            prefix=[histrow(s)for s in e['steps'][:i]]
            key=e['q'],tuple(s['act']for s in prefix),a,u
            data=dict(q=e['q'],stage=z['stage'],prefix=prefix,menu=z['menu'],goal=e['goal'],choices=[u,a])
            if key not in found:found[key]=(data,[])
            assert found[key][0]==data
            body=tokens(u)
            branches0=branches([tokens(v)for v in z['menu']],body,eos)
            p=row['p']+y[:-len(ids)]
            assert len(p)+len(body)+1<=20480
            found[key][1].append(dict(episode=n,t=i,cut=len(row['p']),p=p,y=body+[eos],branch=branches0))
    count['unique']=len(found)
    keys=sorted(found)
    if len(keys)>80:
        rng=Random(35511);keys=sorted(rng.sample(keys,80))
    cases=[];notes=[]
    for i,key in enumerate(keys):
        x,rr=found[key]
        cases.append(dict(idx=i,**x))
        notes.extend(dict(idx=i,**r)for r in rr)
    count['selected_visits']=len(notes)
    return cases,notes,dict(count)

def metadata(cases,notes):
    return [dict(idx=x['idx'],q=x['q'],stage=x['stage'],length=len(x['prefix']),
            proposal_walk=int(x['choices'][0].split()[0]=='go'),actual_walk=int(x['choices'][1].split()[0]=='go'),
            visits=[j for j,y in enumerate(notes)if y['idx']==x['idx']])for x in cases]
