"""No retrieval or templated subgoal is provided to the inference functions."""
from io328 import *
import devices
from roll import Actor,make,send,decode,render,SamplingParams
from turns import replay
from panel import strict
from prepare import held
from goals import normalize,prompt
import re

def decide(e,ss,ids,arm,counts):
    if arm=='N':return ['']*len(ids)
    assert arm in ('L','U')
    texts=[prompt(e.tok,ss[i]['goal'],ss[i]['steps']) for i in ids]
    outs=e.generate(texts,SamplingParams(temperature=0,max_tokens=32),'l' if arm=='L' else 'r3')
    ans=[v.outputs[0] for v in outs]
    counts[0]+=len(ans)
    counts[1]+=sum(len(v.token_ids) for v in ans)
    return list(map(normalize,ans))

def play(e,items,arm,full):
    counts=[0,0]
    e.cost=[0,0]
    states=make(e,items) if full else replay(e,items)
    for s in states:s.update(done=False,ok=False,direct=False,goals=[])
    for t in range(24 if full else 6):
        live=[i for i,s in enumerate(states) if not (s['done'] or s['invalid'] or s['end'])]
        if not live:break
        drafts=decide(e,states,live,arm,counts)
        req=[]
        for i,plan in zip(live,drafts,strict=True):
            s=states[i]
            s['goals'].append(plan)
            p=render(e.spec,s['obs'],[v['act'] for v in s['steps']],plan or s['goal'],s['menu'])
            key=(9840000+s['q']*10000 if full else 9740000+items[i]['idx']*1000)+s['rep']*100+4*t
            req.append((s,p,key,False))
        acts=[None]*len(states)
        for i,v in zip(live,decode(e,'r3',req),strict=True):
            if not v:states[i]['invalid']=True
            else:acts[i]=v[0]
        send(e,states,acts)
        if not full:
            for i in live:
                a=acts[i]
                if not a:continue
                s=states[i]
                if t==0:s['direct']=a.startswith(('go to ','open ','move ','put ')) and a.split()[-2]==s['dest']
                if not a.startswith(('move ','put ')):continue
                s['done']=True
                if ' '.join(a.split()[1:3])!=s['item'] or a.split()[-2]!=s['dest']:continue
                loc=' '.join(a.split()[-2:])
                check=(r'you (?:move|put|place) (?:the )?'+re.escape(s['item'])+
                       r' (?:to|in/on|in|on|into) (?:the )?'+re.escape(loc)+r'\b')
                s['ok']=bool(re.match(check,s['steps'][-1]['obs'].lower()))
        elif (t+1)%8==0:log('turn',arm,t+1,e.cost)
    rows=[]
    for s,x in zip(states,items,strict=True):
        row=dict(q=s['q'],idx=x['idx'],rep=s['rep'],invalid=s['invalid'],goal=s['goal'],
                 goals=s['goals'],steps=s['steps'],n=len(s['goals']),rewritten=sum(bool(g) for g in s['goals']))
        if full:row.update(strict(s['goal'],s['steps']))
        else:row.update(ok=s['ok'],direct=s['direct'])
        rows.append(row)
    return dict(rows=rows,planner=counts,solver=e.cost)

def main():
    assert Path('sealed').is_file()
    full=Path('full').is_file()
    if full:
        items=[dict(q=i,id=x,idx=i,rep=j) for i,x in enumerate(read('parts.json')['dev']) for j in (0,1)]
    else:
        items=[dict(x,rep=j) for x in held('dev') if x['rep']==0 for j in range(3)]
        assert len(items)==24
    e=Actor()
    try:
        for arm in 'NUL':
            key=('full' if full else 'dev')+arm
            if out(key).exists():continue
            chunks=[]
            for i in range(0,len(items),8):
                file=out(key+'_'+str(i))
                if not file.exists():save(file,play(e,items[i:i+8],arm,full))
                chunks.append(read(file))
                log('checked',key,i+len(chunks[-1]['rows']),chunks[-1]['planner'],chunks[-1]['solver'])
            save(out(key),dict(rows=[r for chunk in chunks for r in chunk['rows']],
                          **{key:[sum(c[key][j] for c in chunks) for j in range(2)] for key in ['planner','solver']}))
    finally:e.sim.close()
if __name__=='__main__':main()
