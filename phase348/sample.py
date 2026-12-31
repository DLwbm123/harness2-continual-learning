"""Learn from grounded short deliveries in the training rooms. No native score is requested."""
from io328 import *
import devices
from engine import Actor,SamplingParams
from roll import make,send,decode,render
from history import stem
from goals import ARMS,ordinary,matches
from collections import Counter

def restore(e,rows):
    ids=read('train.json')
    ss=make(e,[dict(id=ids[v['q']],q=v['q'],rep=j) for j,v in enumerate(rows)])
    for i in range(max(len(v['prefix']) for v in rows)):
        send(e,ss,[v['prefix'][i]['act'] if i<len(v['prefix']) else None for v in rows])
    for s,v in zip(ss,rows,strict=True):
        assert not s['end'] and s['goal']==v['original']
        assert s['steps']==v['prefix'] and s['menu']==v['menu']
    return ss

def prompt(e,s,goal):
    assert s['steps'] and len(s['obs'])==len(s['steps'])+1
    return render(e.spec,s['obs'],[x['act'] for x in s['steps']],goal,s['menu'])

def play(e,net,rows,teach):
    horizon=4 if teach else 6
    form=read('form.json')
    ss=restore(e,rows)
    marks=[dict(idx=x['idx'],q=x['q'],key=x['key'],alt=x['alt'],placed=0,wrong=0,bad=0,n=0) for x in rows]
    if teach:assert not Path('sealed').exists() and net=='n4'
    for t in range(horizon):
        ids=[];req=[]
        for i,(x,s,r) in enumerate(zip(rows,ss,marks,strict=True)):
            if s['end'] or any(r[k] for k in ('placed','wrong','bad')):continue
            goal=form.format(x['word'],x['dst']) if teach else x['goal']
            req.append((s,prompt(e,s,goal),x['seed']+t*4,False))
            ids.append(i)
        if not req:break
        actions=[None]*len(rows)
        for i,ans in zip(ids,decode(e,net,req),strict=True):
            if not ans:
                marks[i]['bad']=1
                continue
            cmd=ans[0];actions[i]=cmd
            marks[i]['n']+=1
            w=cmd.split()
            if w[0] in ('put','move'):
                good=w[1:3]==rows[i]['obj'] and w[-2]==rows[i]['dst']
                marks[i]['placed' if good else 'wrong']=1
            elif w[0]=='take':marks[i]['wrong']=1
        if any(actions):send(e,ss,actions)
    for x,s,d in zip(rows,ss,marks,strict=True):
        seq=s['steps'][len(x['prefix']):]
        assert len(seq)==d['n'] and all(v['valid'] and v['act'] in v['menu'] for v in seq)
        if d['placed']:
            assert not s['end'] and seq[-1]['obs'] and seq[-1]['after']
            assert 'nothing happens' not in seq[-1]['obs'].lower()
        if teach:d.update(path=seq,rep=x['rep'])
    return marks

def propose(e,rows):
    assert not Path('sealed').is_file()
    e.cost=[0,0];samples=[]
    for j in range(0,len(rows),15):
        items=[dict(x,rep=r,seed=200000000+x['key']*1000+r*100) for x in rows[j:j+15] for r in range(3)]
        samples.extend(play(e,'n4',items,True))
        log('alternatives',len(samples),e.cost)
    assert len(samples)==93
    save(out('attempts'),dict(cost=e.cost,items=samples))

def explain(e,items,chosen):
    ss=restore(e,items)
    notes={v['idx']:[] for v in items}
    ps=[];refs=[]
    for t in range(max(len(chosen[x['idx']]) for x in items)):
        actions=[None]*len(items)
        for i,(x,s) in enumerate(zip(items,ss,strict=True)):
            path=chosen[x['idx']]
            if t>=len(path):continue
            item=path[t]
            cmd=item['act']
            assert not s['end'] and item['menu']==s['menu'] and cmd in s['menu']
            actions[i]=cmd
            question=prompt(e,s,x['goal'])
            if not t:
                ori=prompt(e,s,x['original'])
                assert ori.count(x['original'])==1 and ori.replace(x['original'],x['goal'])==question
            r=dict(p=e.tokens(question),y=e.tokens(' '+cmd),q=x['q'],idx=x['idx'],step=t,pool=[])
            assert e.tokens('Action: '+cmd)==e.tokens('Action:')+r['y']
            notes[x['idx']].append(r)
            ps.append(question)
            refs.append(r)
        send(e,ss,actions)
    for x,s in zip(items,ss,strict=True):
        assert s['steps']==x['prefix']+chosen[x['idx']]
    calls=tokens=0
    for net in ('n4','I'):
        for start in range(0,len(ps),32):
            indices=[(i,r) for i in range(start,min(start+32,len(ps))) for r in range(2)]
            args=[SamplingParams(temperature=.85,max_tokens=640,top_p=1.,top_k=-1,
                       seed=202000000+1000*refs[i]['idx']+10*refs[i]['step']+j) for i,j in indices]
            outputs=e.generate([ps[i] for i,j in indices],args,net)
            for (i,j),gen in zip(indices,outputs,strict=True):
                v=gen.outputs[0]
                assert refs[i]['p']==list(gen.prompt_token_ids)
                calls+=1;tokens+=len(v.token_ids)
                reason=stem(e,v)
                if reason:refs[i]['pool'].append(reason)
    return notes,[calls,tokens]

def prepare(e):
    assert not Path('sealed').exists()
    rows=read('requests.json')
    if not out('attempts').is_file():propose(e,rows)
    a=read(out('attempts'))
    good=sorted((v for v in a['items'] if v['placed']),key=lambda x:(x['n'],x['rep']))
    chosen={}
    for v in good:chosen.setdefault(v['idx'],v['path'])
    items=[x for x in rows if x['idx'] in chosen]
    notes,cost=explain(e,items,chosen) if items else ({},[0,0])
    pairs,info=matches(rows,notes)
    trials=[{k:v for k,v in x.items() if k!='path'} for x in a['items']]
    info.update(rollouts=trials,cost=a['cost'],explanations=cost,paths=len(chosen),
                steps=sum(map(len,chosen.values())),replies=sum(len(z['pool']) for seq in notes.values() for z in seq))
    save(out('targets'),dict(items=pairs,notes=notes))
    save(out('selection'),info)
    log('certificate',info['matched'],info['targets'],info['questions'],info['ready'])

def evaluate(e):
    assert read('sealed')['models']==list(ARMS)
    rows=read('requests.json')
    matched=read(out('selection'))['items']
    keys=sorted({i for t in matched for i in (t['a'],t['b'])})
    alt=[dict(rows[i],seed=203000000+rows[i]['key']*1000+r*100,rep=r) for i in keys for r in range(2)]
    assert len(alt)<=62
    other=ordinary()
    tasks=[(4,q,x,j) for q,x in enumerate(read('train.json')) for j in range(8)]
    assert len(tasks)==72
    for arm in ARMS:
        dest=out('probe'+arm)
        if not dest.is_file():
            e.cost=[0,0]
            p=play(e,arm,alt,False)
            external=play(e,arm,other,False)
            assert len(p)==2*len(keys) and len(external)==32
            save(dest,dict(switch=p,hold=external,cost=e.cost))
            log('conditional',arm,e.cost)
        f=out('test'+arm)
        if not f.is_file():
            os.environ['SEEDBLOCK']='204000000'
            data=e.play(tasks,arm,'plain')
            assert len(data)==len(tasks) and all((v['q'],v['rep'],v['f'])==(q,r,family)
               and not v['trigger'] and all(not t['m'] for t in v['rows'])
               for v,(family,q,_,r) in zip(data,tasks,strict=True))
            save(f,data)
        log('checked',arm)

def main():
    key=read('job.json')
    e=Actor()
    try:
        if key=='prepare':prepare(e)
        else:
            assert key=='check'
            evaluate(e)
    finally:e.sim.close()

if __name__=='__main__':main()
