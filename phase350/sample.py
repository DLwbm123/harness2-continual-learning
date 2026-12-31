"""Paired next-milestone forks, then unaided rollouts of the sealed adapters."""
from io328 import *
import devices
from engine import Actor,SamplingParams,pick
from roll import make,send,plain,decode
from records import screen,progress,comparison_summary
from measure import ARMS
from replies import stem

def restore(e,examples):
    ss=make(e,[dict(id=x['id'],q=x['q'],rep=r)for x,r,k in examples])
    for t in range(max(len(x['prefix'])for x,r,k in examples)):
        send(e,ss,[x['prefix'][t]['act'] if t<len(x['prefix']) else None for x,r,k in examples])
    for s,(x,r,k) in zip(ss,examples,strict=True):
        assert not s['end'] and s['goal']==x['goal'] and s['steps']==x['prefix']
        assert x['old']in s['menu']==x['route'][0]['menu']
    return ss

def trial(e,cases,reps):
    keys=[(x,r,k) for x in cases for r in reps for k in (('plain','forced')if r<2 else ('plain','forced','start'))]
    ss=restore(e,keys)
    ids={(x['idx'],r,k):i for i,(x,r,k) in enumerate(keys)}
    result=[dict(hit=0,stop=0,bad=0,n=0,first=None)for _ in keys]
    notes={}
    def seed(x,r,t):return 220000000+x['idx']*10000+r*1000+t*4
    for t in range(6):
        actions=[None]*len(keys)
        for k,model in [('plain','Y'),('start','n4')]:
            indices=[i for i,(_,_,branch)in enumerate(keys) if not result[i]['stop'] and
                       (branch==k or (k=='plain' and branch=='forced' and t>0))]
            if not indices:continue
            ps=[plain(e,ss[i])for i in indices]
            if t==0 and k=='plain' and reps[0]==0:
                pending=list(range(len(indices)))
                for attempt in range(2):
                    if not pending:break
                    args=[SamplingParams(temperature=.85,max_tokens=640,top_p=1.,top_k=-1,
                         seed=seed(*keys[indices[j]][:2],0)+attempt)for j in pending]
                    outs=e.generate([ps[j]for j in pending],args,model)
                    again=[]
                    for j,gen in zip(pending,outs,strict=True):
                        i=indices[j];v=gen.outputs[0];x,r,_=keys[i]
                        e.cost[0]+=1;e.cost[1]+=len(v.token_ids)
                        assert e.tokens(ps[j])==list(gen.prompt_token_ids)
                        reason=stem(e,v)
                        if reason:
                            y=e.tokens(' '+x['old'])
                            assert e.tokens('Action: '+x['old'])==e.tokens('Action:')+y
                            rec=dict(p=list(gen.prompt_token_ids)+reason,y=y)
                            assert len(rec['p'])+len(y)<=20480
                            notes.setdefault((x['idx'],r),rec)
                        a,_=pick(v.text,ss[i]['menu'])
                        if a:actions[i]=a
                        else:again.append(j)
                    pending=again
            else:
                req=[(ss[i],txt,seed(*keys[i][:2],t),False)for i,txt in zip(indices,ps,strict=True)]
                for i,got in zip(indices,decode(e,model,req),strict=True):
                    if got:actions[i]=got[0]
        if t==0:
            for i,(x,r,k) in enumerate(keys):
                if k=='forced':
                    j=ids[x['idx'],r,'plain']
                    assert plain(e,ss[i])==plain(e,ss[j])
                    if actions[j]==x['old']:
                        result[i].update(stop=1,shared=j)
                        continue
                    actions[i]=x['old']
                result[i]['first']=actions[i]
        for i,a in enumerate(actions):
            if not result[i]['stop'] and a is None:result[i].update(bad=1,stop=1)
        if not any(actions):break
        send(e,ss,actions)
        for i,(x,r,k) in enumerate(keys):
            if not actions[i]:continue
            s=ss[i]
            result[i]['n']+=1
            score=progress(s['goal'],[u['act']for u in s['steps']])
            assert score>=x['v0']-1.e-7
            if score>=x['v1']-1.e-7:result[i].update(hit=1,stop=1)
            elif s['end']:result[i]['stop']=1
    outrows=[]
    for x in cases:
        idx=x['idx']
        for r in reps:
            a=result[ids[idx,r,'plain']];w=result[ids[idx,r,'forced']]
            if 'shared'in w:w=result[w['shared']]
            v=result[ids[idx,r,'start']]if r>=2 else None
            outrows.append(dict(idx=idx,f=x['f'],q=x['q'],stage=x['stage'],rep=r,
                different=int(a['first']!=x['old']),plain=a['hit'],forced=w['hit'],
                start=v['hit']if v else None,bad_plain=a['bad'],bad_forced=w['bad'],bad_start=v['bad']if v else None,
                n_plain=a['n'],n_forced=w['n']))
    return outrows,notes

def prepare(e):
    cases=read('examples.json')
    rows=[];targets=[];bills=[]
    for reps in [(0,1),(2,3)]:
        e.cost=[0,0]
        for pos in range(0,len(cases),10):
            path=out('batch'+str(reps[0])+str(pos))
            group=cases[pos:pos+10]
            if not path.is_file():
                mark=list(e.cost)
                records,memo=trial(e,group,reps)
                usable=[dict(idx=x['idx'],f=x['f'],q=x['q'],stage=x['stage'],
                          notes=[memo[x['idx'],r]for r in reps if (x['idx'],r)in memo])for x in group] if not reps[0] else []
                save(path,dict(rows=records,data=usable,cost=[a-b for a,b in zip(e.cost,mark)]))
            batch=read(path)
            rows.extend(batch['rows']);targets.extend(batch['data']);bills.append(batch['cost'])
            log('forks',reps[0],pos+len(group),batch['cost'])
        if reps[0]==0:
            assert len(rows)==80 and len(targets)==40 and not Path('sealed').exists()
            info=screen(cases,rows,targets)
            if out('chosen').exists():assert info==read(out('chosen'))
            else:save(out('chosen'),info)
            save(out('teachers'),dict(items=targets))
            log('chosen',info['selected'],info['ready'])
    assert len(rows)==160 and len({(v['idx'],v['rep'])for v in rows})==len(rows)
    info=read(out('chosen'))
    save(out('comparisons'),dict(rows=rows,cost=bills,summary=comparison_summary(rows,info)))
    log('confirmation sealed')

def evaluate(e):
    assert read('sealed')['models']==list(ARMS)
    data=read('cohort.json')
    os.environ['SEEDBLOCK']='226000000'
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
        else:evaluate(e)
    finally:e.sim.close()
