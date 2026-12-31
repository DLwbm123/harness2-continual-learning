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
            key=283000000+x['idx']*10000+r*1000+t*4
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
    from tokenizers import Tokenizer
    from records import source
    from history import extract,metadata
    assert not Path('sealed').exists()
    train=read('train.json');assert len(train)==9
    episodes=[]
    for k in (1,2):
        os.environ['SEEDBLOCK']=str(280000000+k*1000000)
        f=out('train'+str(k))
        if not f.is_file():
            jobs=[(4,q,x,j)for q,x in enumerate(train)for j in range(8)]
            save(f,e.play(jobs,'G4','plain'))
        items=read(f);episodes.extend(items)
        assert {(x['q'],x['rep'])for x in items}=={(q,r)for q in range(9)for r in range(8)}
    tok=Tokenizer.from_file('model/tokenizer.json')
    eos=tok.token_to_id(read('model/tokenizer_config.json')['eos_token'])
    assert eos==e.tok.eos_token_id
    cases,notes,counts=extract(episodes,source(),tok,eos)
    meta=metadata(cases,notes)
    log('conflicts',len(cases),len(notes),counts)
    runs=[];e.cost=[0,0]
    for pos in range(0,len(cases),16):
        part=cases[pos:pos+16]
        ss=restore(e,part,1)
        for s,x in zip(ss,part,strict=True):
            p=e.tokens(plain(e,s))
            for j in meta[x['idx']]['visits']:
                t=notes[j]
                assert x['idx']==t['idx']and p==t['p'][:t['cut']]
        runs.extend(run_pair(e,part,(0,1)))
        log('estimate',len(runs),e.cost)
    chosen=choose(meta,runs)
    save('examples.json',cases)
    save(out('contexts'),notes)
    save(out('calibration'),dict(meta=meta,runs=runs,cost=e.cost,training=counts))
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
    for tag in ARMS:
        if out('free'+tag).exists():continue
        e.cost=[0,0];items=[]
        for start in range(0,len(states),32):
            batch=states[start:start+32]
            ss=restore(e,batch,1)
            keys=[(s,x,r)for s,x in zip(ss,batch,strict=True)for r in range(2)]
            req=[(s,plain(e,s),284000000+100*x['idx']+r*4,False)for s,x,r in keys]
            for (s,x,r),reply in zip(keys,decode(e,tag,req),strict=True):
                a=reply[0]if reply else None
                code=x['choices'].index(a)if a in x['choices']else (-1 if a else -2)
                items.append(dict(idx=x['idx'],rep=r,pick=code))
        save(out('free'+tag),dict(data=items,cost=e.cost))
        log('responses',tag,len(items),e.cost)

def evaluate(e):
    assert read('sealed')['models']==list(ARMS)
    data=read('cohort.json')
    os.environ['SEEDBLOCK']='286000000'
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
