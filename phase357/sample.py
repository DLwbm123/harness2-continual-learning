"""Unassisted student rollouts at each prefix with exact same-seed continuation sharing."""
from io328 import *
import devices
from engine import Actor,SamplingParams,pick
from template import render
from roll import make,send,plain,decode
from records import credit
from windows import extend,panel
from measure import ARMS,choose

def chunks(items,n):
    for j in range(0,len(items),n):
        yield items[j:j+n]

def restore(e,cases,lanes):
    ids=read('train.json')
    ss=make(e,[dict(id=ids[x['q']],q=x['q'],rep=r)for x in cases for r in range(lanes)])
    xx=[x for x in cases for r in range(lanes)]
    for t in range(max(len(x['prefix'])for x in xx)):
        act=[x['prefix'][t]['act']if t<len(x['prefix'])else None for x in xx]
        assert all(a is None or (not s['end']and a in s['menu'])for s,a in zip(ss,act,strict=True))
        send(e,ss,act)
    for s,x in zip(ss,xx,strict=True):
        assert s['goal']==x['goal']and s['steps']==x['prefix']
        assert (s['end'] and x['menu']is None)or(not s['end'] and s['menu']==x['menu'])
    return ss

def score(s):
    return credit(s['goal'],[t['act']for t in s['steps']])

def nodes(paths):
    result=[]
    for p in paths:
        x=p['source'];rr=p['route']
        for t in range(len(rr)+1):
            prefix=x['prefix']+rr[:t]
            menu=prefix[-1]['after'] if prefix else x['menu']
            cmd=rr[t]['act']if t<len(rr)else None
            assert len(prefix)<=16 and (cmd is None or cmd in menu)
            result.append(dict(idx=x['idx'],t=t,cmd=cmd,q=x['q'],goal=x['goal'],prefix=prefix,menu=menu))
    return result

def stem(e,v):
    if 'Action:'not in v.text:return []
    txt=v.text.rsplit('Action:',1)[0]+'Action:'
    ids=e.tokens(txt)
    if ids!=list(v.token_ids[:len(ids)]):return []
    if e.tok.decode(ids,skip_special_tokens=False,clean_up_tokenization_spaces=False)!=txt:return []
    return ids

def first_reply(e,requests,log):
    # Use the final sampled answer that determined each unassisted action or stop.
    answers=[None]*len(requests);records=[None]*len(requests)
    for trial in range(2):
        todo=[i for i,v in enumerate(answers)if v is None]
        if not todo:break
        params=[SamplingParams(temperature=.85,max_tokens=640,top_p=1.,top_k=-1,
            seed=requests[i][2]+trial)for i in todo]
        data=e.generate([requests[i][1]for i in todo],params,'G4')
        for i,t in zip(todo,data,strict=True):
            state,text,seed,keep=requests[i]
            reply=t.outputs[0];e.cost[0]+=1;e.cost[1]+=len(reply.token_ids)
            action,_=pick(reply.text,state['menu'])
            if action:answers[i]=(action,None)
            if keep and log:
                assert list(t.prompt_token_ids)==e.tokens(text)
                head=stem(e,reply)
                records[i]=list(t.prompt_token_ids)+head if head else []
    return answers,records

def release(e,group,reps,examples):
    # All prefixes use the same seed at the same absolute decision time.
    # If the unassisted next command matches, both continuation paths coincide.
    states=nodes(group);count=len(reps)
    ss=restore(e,states,count)
    rows=[(x,r)for x in states for r in reps]
    matched=set();captured={};ok={}
    for turn in range(16):
        live=[i for i,s in enumerate(ss)if i not in matched and not s['invalid']and not s['end']and len(s['steps'])<16]
        if not live:break
        requests=[]
        for i in live:
            x,r=rows[i];s=ss[i]
            assert len(s['steps'])==len(x['prefix'])+turn
            seed=303000000+x['idx']*10000+r*1000+len(s['steps'])*4
            requests.append((s,plain(e,s),seed,turn==0 and x['cmd']is not None))
        actions=[None]*len(ss)
        replies,notes=first_reply(e,requests,examples is not None)
        for i,ans,note in zip(live,replies,notes,strict=True):
            x,r=rows[i]
            if turn==0 and x['cmd']is not None:
                ok[i]=int(ans is not None)
                if note:
                    y=e.tokens(' '+x['cmd'])
                    assert y and len(note)+len(y)<=20480
                    assert e.tokens('Action: '+x['cmd'])==e.tokens('Action:')+y
                    captured[i]=len(examples)
                    examples.append(dict(idx=x['idx'],t=x['t'],rep=r,p=note,y=y))
            if ans is None:ss[i]['invalid']=True
            elif turn==0 and ans[0]==x['cmd']:matched.add(i)
            else:actions[i]=ans[0]
        if not any(actions):break
        send(e,ss,actions)
    results=[];shared={}
    for i in reversed(range(len(rows))):
        x,r=rows[i];s=ss[i]
        if i in matched:
            end,failed=shared[x['idx'],x['t']+1,r]
        else:
            assert s['invalid']or s['end']or len(s['steps'])==16
            end=score(s);failed=int(s['invalid'])
        shared[x['idx'],x['t'],r]=(end,failed)
        results.append(dict(idx=x['idx'],t=x['t'],rep=r,matched=int(i in matched),
                  note=captured.get(i,-1),legal=ok.get(i,-1),final=end,stop=failed,extra=len(s['steps'])-len(x['prefix'])))
    return list(reversed(results))

def estimates(e,paths,reps,examples=None):
    e.cost=[0,0];rr=[];buf=[];lanes=0
    for path in paths:
        n=(len(path['route'])+1)*len(reps)
        if lanes+n>88:
            rr.extend(release(e,buf,reps,examples))
            log('release',reps[0],len(rr),e.cost)
            buf=[];lanes=0
        buf.append(path);lanes+=n
    if buf:rr.extend(release(e,buf,reps,examples))
    log('release done',reps[0],len(rr),e.cost)
    return dict(runs=rr,cost=e.cost)

def prepare(e):
    assert not Path('sealed').exists()
    paths=extend(read('../trial356/examples.json'),credit)
    assert len(paths)==42 and len({p['source']['q']for p in paths})==8
    log('histories',len(paths),sum(len(p['route'])for p in paths))
    examples=[]
    z=estimates(e,paths,(0,1,2,3),examples)
    z.update(paths=panel(paths),lengths=[len(v['y'])for v in examples])
    choice=choose(z)
    save('examples.json',paths)
    save(out('contexts'),examples)
    save(out('calibration'),z)
    save(out('chosen'),choice)
    log('frozen choices',len(choice['use']),choice['parents'],choice['ready'])

def validate(e):
    assert Path('sealed').exists()
    save(out('validation'),estimates(e,read('examples.json'),(4,5)))

def responses(e):
    assert read('sealed')['models']==list(ARMS)
    states=[x for x in nodes(read('examples.json'))if x['cmd']is not None]
    for tag in ARMS:
        if out('free'+tag).exists():continue
        e.cost=[0,0];items=[]
        for batch in chunks(states,44):
            ss=restore(e,batch,1)
            keys=[(s,x,r)for s,x in zip(ss,batch,strict=True)for r in range(2)]
            req=[(s,plain(e,s),304000000+x['idx']*10000+r*1000+x['t']*4,False)for s,x,r in keys]
            for (s,x,r),reply in zip(keys,decode(e,tag,req),strict=True):
                a=reply[0]if reply else None
                code=1 if a==x['cmd']else (0 if a else -1)
                items.append(dict(idx=x['idx'],t=x['t'],rep=r,pick=code))
        save(out('free'+tag),dict(data=items,cost=e.cost))
        log('responses',tag,len(items),e.cost)

def evaluate(e):
    assert read('sealed')['models']==list(ARMS)
    data=read('cohort.json')
    os.environ['SEEDBLOCK']='306000000'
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
