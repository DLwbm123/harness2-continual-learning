"""Measure full, unassisted continuations after every prefix of a proposed old behavior."""
from io328 import *
import devices
from engine import Actor,SamplingParams,pick
from template import render
from roll import make,send,plain,decode
from records import credit
from windows import select,short,panel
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

def propose(e,states,old):
    form=read('form.json')
    answers=[];logrow=[]
    for part in chunks(states,40):
        ss=restore(e,part,2);xx=[x for x in part for _ in range(2)]
        alive=list(range(len(ss)))
        for t in range(4):
            if not alive:break
            jobs=[]
            for i in alive:
                s=ss[i];x=xx[i]
                assert not s['end']and score(s)==x['stage']
                if old:
                    goal=short(form,s['goal'])
                    prompt=render(e.spec,s['obs'],[z['act']for z in s['steps']],goal,s['menu'])
                else:prompt=plain(e,s)
                seed=291000000+x['idx']*10000+s['rep']*1000+t*4
                jobs.append((s,prompt,seed,False))
            actions=[None]*len(ss)
            for i,res in zip(alive,decode(e,'r3',jobs),strict=True):
                if res is None:ss[i]['invalid']=True
                else:actions[i]=res[0]
            if not any(actions):break
            send(e,ss,actions)
            alive=[i for i in alive if not ss[i]['end']and not ss[i]['invalid']and score(ss[i])==xx[i]['stage']]
        for x,s in zip(xx,ss,strict=True):
            route=s['steps'][len(x['prefix']):]
            ok=score(s)>x['stage']
            assert len(route)<=4 and (not ok or (not s['invalid']and len(route)))
            logrow.append(dict(idx=x['idx'],rep=s['rep'],length=len(route),success=int(ok),invalid=int(s['invalid'])))
            if ok:
                answers.append(dict(idx=x['idx'],source=x,route=route,rep=s['rep']))
    selected={}
    for t in sorted(answers,key=lambda x:(x['idx'],len(x['route']),x['rep'])):
        selected.setdefault(t['idx'],t)
    return logrow,list(selected.values())

def nodes(paths):
    result=[]
    for p in paths:
        x=p['source'];rr=p['route']
        for t in range(len(rr)+1):
            prefix=x['prefix']+rr[:t]
            menu=prefix[-1]['after']
            cmd=rr[t]['act']if t<len(rr)else None
            assert len(prefix)<=16 and (cmd is None or cmd in menu)
            assert (credit(x['goal'],[s['act']for s in prefix])>x['stage'])==(cmd is None)
            result.append(dict(idx=x['idx'],t=t,cmd=cmd,q=x['q'],goal=x['goal'],prefix=prefix,menu=menu))
    return result

def stem(e,v):
    if 'Action:'not in v.text:return []
    txt=v.text.rsplit('Action:',1)[0]+'Action:'
    ids=e.tokens(txt)
    if ids!=list(v.token_ids[:len(ids)]):return []
    if e.tok.decode(ids,skip_special_tokens=False,clean_up_tokenization_spaces=False)!=txt:return []
    return ids

def notes(e,paths):
    examples=[];views=[]
    for group in chunks([x for x in nodes(paths)if x['cmd']is not None],24):
        ss=restore(e,group,1);text=[];params=[]
        for s,x in zip(ss,group,strict=True):
            for r in range(4):
                text.append(plain(e,s))
                seed=292000000+x['idx']*10000+r*1000+x['t']*4
                params.append(SamplingParams(temperature=.85,max_tokens=640,top_p=1.,top_k=-1,seed=seed))
        outs=e.generate(text,params,'G4')
        for j,(x,s)in enumerate(zip(group,ss,strict=True)):
            y=e.tokens(' '+x['cmd'])
            assert y and e.tokens('Action: '+x['cmd'])==e.tokens('Action:')+y
            keep=[];bad=hit=0
            for r in range(4):
                i=4*j+r
                reply=outs[i].outputs[0];e.cost[0]+=1;e.cost[1]+=len(reply.token_ids)
                assert e.tokens(text[i])==list(outs[i].prompt_token_ids)
                act,_=pick(reply.text,s['menu'])
                hit+=int(act==x['cmd']);bad+=int(not act)
                context=stem(e,reply)
                if not context:continue
                p=list(outs[i].prompt_token_ids)+context
                assert len(p)+len(y)<=20480
                keep.append(len(examples))
                examples.append(dict(idx=x['idx'],t=x['t'],p=p,y=y))
            views.append(dict(idx=x['idx'],t=x['t'],notes=keep,bad=bad,hit=hit,length=len(y),verb=x['cmd'].split()[0]))
    return views,examples

def release(e,group,reps):
    # All prefixes use the same seed at the same absolute decision time.
    # If the unassisted next command matches, both continuation paths coincide.
    states=nodes(group);count=len(reps)
    ss=restore(e,states,count)
    rows=[(x,r)for x in states for r in reps]
    matched=set()
    for turn in range(16):
        live=[i for i,s in enumerate(ss)if i not in matched and not s['invalid']and not s['end']and len(s['steps'])<16]
        if not live:break
        requests=[]
        for i in live:
            x,r=rows[i];s=ss[i]
            assert len(s['steps'])==len(x['prefix'])+turn
            seed=293000000+x['idx']*10000+r*1000+len(s['steps'])*4
            requests.append((s,plain(e,s),seed,False))
        actions=[None]*len(ss)
        for i,ans in zip(live,decode(e,'G4',requests),strict=True):
            x,r=rows[i]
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
                  final=end,stop=failed,extra=len(s['steps'])-len(x['prefix'])))
    return list(reversed(results))

def estimates(e,paths,reps):
    e.cost=[0,0];rr=[];buf=[];lanes=0
    for path in paths:
        n=(len(path['route'])+1)*len(reps)
        if lanes+n>88:
            rr.extend(release(e,buf,reps))
            log('release',reps[0],len(rr),e.cost)
            buf=[];lanes=0
        buf.append(path);lanes+=n
    if buf:rr.extend(release(e,buf,reps))
    log('release done',reps[0],len(rr),e.cost)
    return dict(runs=rr,cost=e.cost)

def prepare(e):
    assert not Path('sealed').exists()
    data=read(Path('../trial355')/out('train1'))+read(Path('../trial355')/out('train2'))
    states,counts=select(data)
    log('states',len(states),counts)
    e.cost=[0,0];full,_=propose(e,states,False);a=e.cost
    e.cost=[0,0];old,paths=propose(e,states,True);b=e.cost
    log('paths',sum(w['success']for w in full),sum(w['success']for w in old),len(paths),a,b)
    e.cost=[0,0];views,examples=notes(e,paths);c=e.cost
    log('notes',len(examples),len(views),c)
    z=estimates(e,paths,(0,1,2,3))
    z.update(available=panel(states),counts=counts,original=full,single=old,views=views,
             paths=[dict(idx=p['idx'],length=len(p['route']),rep=p['rep'])for p in paths],
             sample_cost=[a,b,c])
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
            req=[(s,plain(e,s),294000000+x['idx']*10000+r*1000+x['t']*4,False)for s,x,r in keys]
            for (s,x,r),reply in zip(keys,decode(e,tag,req),strict=True):
                a=reply[0]if reply else None
                code=1 if a==x['cmd']else (0 if a else -1)
                items.append(dict(idx=x['idx'],t=x['t'],rep=r,pick=code))
        save(out('free'+tag),dict(data=items,cost=e.cost))
        log('responses',tag,len(items),e.cost)

def evaluate(e):
    assert read('sealed')['models']==list(ARMS)
    data=read('cohort.json')
    os.environ['SEEDBLOCK']='296000000'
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
