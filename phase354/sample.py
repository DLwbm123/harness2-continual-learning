"""Intervene at a replayed public history, then return control to the original unassisted agent."""
from io328 import *
import devices
from engine import Actor,SamplingParams,pick
from roll import make,send,plain,decode
from records import HORIZON,delta,credit
from measure import ARMS,choose

def restore(e,cases,lanes):
    ids=read('train.json')
    items=[dict(id=ids[x['q']],q=x['q'],rep=r)for x in cases for r in range(lanes)]
    ss=make(e,items)
    xx=[x for x in cases for r in range(lanes)]
    for t in range(max(len(x['prefix'])for x in xx)):
        send(e,ss,[x['prefix'][t]['act']if t<len(x['prefix'])else None for x in xx])
    for s,x in zip(ss,xx,strict=True):
        assert s['goal']==x['goal'] and s['steps']==x['prefix'] and s['menu']==x['menu'] and not s['end']
        assert all(a in s['menu']for a in x['choices'])
    return ss

def stem(e,v):
    if 'Action:'not in v.text:return []
    text=v.text.rsplit('Action:',1)[0]+'Action:'
    ids=e.tokens(text)
    if ids!=list(v.token_ids[:len(ids)]):return []
    if e.tok.decode(ids,skip_special_tokens=False,clean_up_tokenization_spaces=False)!=text:return []
    return ids

def original(e,cases):
    ss=restore(e,cases,1)
    result=[]
    for i,x in enumerate(cases):
        p=plain(e,ss[i]);tokens=e.tokens(p);ys=[]
        for command in x['choices']:
            y=e.tokens(' '+command)
            assert y and e.tokens('Action: '+command)==e.tokens('Action:')+y
            ys.append(y)
        result.append(dict(idx=x['idx'],p=tokens,commands=ys,notes=[None,None],matched=[-2,-2]))
    tasks=[(i,r)for i in range(len(cases))for r in range(2)]
    for attempt in range(2):
        if not tasks:break
        opts=[SamplingParams(temperature=.85,max_tokens=640,top_p=1.,top_k=-1,
              seed=265000000+cases[i]['idx']*100+r*4+attempt)for i,r in tasks]
        texts=[plain(e,ss[i])for i,r in tasks]
        generations=e.generate(texts,opts,'G4')
        again=[]
        for (i,r),z in zip(tasks,generations,strict=True):
            v=z.outputs[0];record=result[i]
            e.cost[0]+=1;e.cost[1]+=len(v.token_ids)
            assert record['p']==list(z.prompt_token_ids)
            y=stem(e,v)
            if not y:again.append((i,r));continue
            assert len(record['p'])+len(y)+max(map(len,record['commands']))<=20480
            record['notes'][r]=y
            act,_=pick(v.text,ss[i]['menu'])
            record['matched'][r]=cases[i]['choices'].index(act)if act in cases[i]['choices']else (-1 if act else -2)
        tasks=again
    return result

def run_pair(e,cases,reps):
    lanes=2*len(reps);ss=restore(e,cases,lanes)
    desc=[(x,r,k)for x in cases for r in reps for k in (0,1)]
    for j in range(0,len(ss),2):
        assert plain(e,ss[j])==plain(e,ss[j+1])
    send(e,ss,[x['choices'][k]for x,r,k in desc])
    for t in range(1,HORIZON):
        todo=[i for i,s in enumerate(ss)if not s['end']and not s['invalid']]
        if not todo:break
        requests=[]
        for i in todo:
            x,r,k=desc[i]
            key=266000000+x['idx']*10000+r*1000+t*4
            requests.append((ss[i],plain(e,ss[i]),key,False))
        acts=[None]*len(ss)
        for i,reply in zip(todo,decode(e,'G4',requests),strict=True):
            if reply is None:ss[i]['invalid']=True
            else:acts[i]=reply[0]
        if not any(acts):break
        send(e,ss,acts)
    info=[]
    for s,(x,r,k)in zip(ss,desc,strict=True):
        t=len(x['prefix']);a=[v['act']for v in s['steps']]
        assert 1<=len(a)-t<=HORIZON and len(a)<=16 and a[t]==x['choices'][k]
        assert credit(x['goal'],a[:t])==x['stage']
        info.append(dict(idx=x['idx'],rep=r,option=k,stop=int(s['invalid']),steps=len(a)-t,
                         change=delta(x['goal'],a[:t],a[t:],s['invalid'])))
    return info

def prepare(e):
    assert not Path('sealed').exists()
    examples=read('examples.json');runs=[];rows=[]
    e.cost=[0,0]
    for i in range(0,len(examples),16):
        part=examples[i:i+16]
        rows.extend(original(e,part))
        runs.extend(run_pair(e,part,(0,1)))
        log('estimate',len(rows),len(runs),e.cost)
    meta=[dict(idx=x['idx'],q=x['q'],stage=x['stage'],length=len(x['prefix']),logged=x['logged'],
            support=x['support'],origins=x['origins'],usable=all(y['notes']),matched=y['matched'])
            for x,y in zip(examples,rows,strict=True)]
    chosen=choose(meta,runs)
    save(out('calibration'),dict(meta=meta,runs=runs,cost=e.cost))
    save(out('contexts'),rows)
    save(out('chosen'),chosen)
    log('frozen choices',len(chosen['use']),chosen['parents'],chosen['ready'])

def validate(e):
    assert Path('sealed').exists()
    sample=read('examples.json');results=[]
    e.cost=[0,0]
    for i in range(0,len(sample),16):
        part=sample[i:i+16]
        results.extend(run_pair(e,part,(2,3)))
        log('validate',len(results),e.cost)
    save(out('validation'),dict(runs=results,cost=e.cost))
    
def responses(e):
    assert read('sealed')['models']==list(ARMS)
    states=read('examples.json')
    for tag in ARMS[1:]:
        if out('free'+tag).exists():continue
        e.cost=[0,0];items=[]
        for start in range(0,len(states),32):
            batch=states[start:start+32]
            ss=restore(e,batch,1)
            keys=[(s,x,r)for s,x in zip(ss,batch,strict=True)for r in range(2)]
            req=[(s,plain(e,s),268000000+100*x['idx']+r*4,False)for s,x,r in keys]
            for (s,x,r),reply in zip(keys,decode(e,tag,req),strict=True):
                a=reply[0]if reply else None
                code=x['choices'].index(a)if a in x['choices']else (-1 if a else -2)
                items.append(dict(idx=x['idx'],rep=r,pick=code))
        save(out('free'+tag),dict(data=items,cost=e.cost))
        log('responses',tag,len(items),e.cost)
        
def evaluate(e):
    assert read('sealed')['models']==list(ARMS)
    data=read('cohort.json')
    os.environ['SEEDBLOCK']='276000000'
    for tag in ARMS:
        for panel,fs in [('new',(4,)),('old',(0,1,2,3))]:
            path=out(panel+tag)
            if path.exists():continue
            jobs=[(f,q,x,r)for f in fs for q,x in enumerate(data[f])for r in range(8 if f in (0,4) else 4)]
            result=e.play(jobs,tag,'plain')
            assert len(result)==(72 if panel=='new' else 80)
            assert all((u['q'],u['rep'],u['f'])==(q,r,f) and not u['trigger'] and all(not z['m']for z in u['rows'])
                   for u,(f,q,x,r)in zip(result,jobs,strict=True))
            save(path,result)
            log('checked',tag,panel,len(result))


if __name__=='__main__':
    e=Actor()
    try:
        if read('job.json')=='prepare':prepare(e)
        else:
            if not out('validation').is_file():validate(e)
            if read('sealed')['models']:
                responses(e)
                evaluate(e)
    finally:e.sim.close()
