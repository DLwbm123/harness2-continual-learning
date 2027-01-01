"""Obtain real teacher prefixes. Optimize only on the student's unassisted continuation."""
from io328 import *
import random,re
if __name__=='__main__':import devices
from engine import Actor,SamplingParams,pick,segment
from template import render
from roll import make,send,plain,decode
from records import credit
from core import credit as award
from schedule import TRAIN,N,ROUNDS,label,path,select,assignment,shuffle,summarize,grouped,arms

def level(s):
    return credit(s['goal'],[x['act']for x in s['steps']])

def mark(s):
    x=level(s)
    t=len(s['steps'])
    last=s['cuts']
    history=[a['act']for a in s['steps']]
    if not s['end']and x==0 and not last[2] and not last[1]and any(credit(s['goal'],history+[a])==1 for a in s['menu']):
        last[1]=t
    if x==1 and not last[2]:last[2]=t
    if x>=2 and not last[3]:last[3]=t

def guide(e,k):
    assert not Path('sealed').exists()
    jobs=[dict(q=q,rep=i,id=j)for q,j in enumerate(read('train.json'))for i in range(8)]
    states=make(e,jobs);e.cost=[0,0];form=read('form.json')
    for s in states:
        words=s['goal'].rstrip(' .!').split()
        assert words.count('two')==1
        s.update(old=form.format(words[words.index('two')+1],words[-1]),cuts=[0,0,0,0])
    for t in range(8):
        active=[s for s in states if not s['invalid'] and not s['end'] and not s['cuts'][3]]
        if not active:break
        req=[]
        for s in active:
            assert len(s['steps'])==t
            obs=s['obs'] if t else [s['obs'][0].rsplit('Your task is to:',1)[0]+'Your task is to: '+s['old']]
            text=render(e.spec,obs,[x['act']for x in s['steps']],s['old'],s['menu'])
            req.append((s,text,331000000+s['q']*10000+s['rep']*100+t*4,False))
        answers=decode(e,'r3'if k=='P'else 'base',req)
        actions=[None]*len(states)
        for s,z in zip(active,answers,strict=True):
            if z is None:s['invalid']=True
            else:actions[s['q']*8+s['rep']]=z[0]
        if any(actions):send(e,states,actions)
        for s in active:
            if not s['invalid']:mark(s)
    info=[];traces={}
    for s in states:
        key=(s['q'],s['rep'])
        info.append(dict(q=key[0],rep=key[1],cuts=s['cuts'],steps=len(s['steps']),stop=int(s['invalid'])))
        traces[key]=dict(goal=s['goal'],steps=s['steps'])
    chosen=select(info)
    routes=[traces[x['q'],x['rep']]for x in chosen]
    return dict(data=info,cost=e.cost,choice=chosen),routes

def build(e):
    a={}
    for k in ('P','B'):
        if not out('teach'+k).is_file():
            z,bank=guide(e,k)
            save('routes'+k+'.json',bank)
            save(out('teach'+k),z)
        a[k]=read(out('teach'+k))
        log('teacher',k,[[x['cuts'][j] for x in a[k]['choice']] for j in (1,2,3)],a[k]['cost'])
    from measure import eligible
    f=read('routesP.json');g=read('routesB.json');agree=[]
    for i,(x,y)in enumerate(zip(f,g,strict=True)):
        assert x['goal']==y['goal']
        common=0
        for u,v in zip(x['steps'],y['steps']):
            if u!=v:break
            common+=1
        agree.append(common)
    a['same']=agree
    a['allowed']=eligible(a)
    save(out('teachers'),a)

def starting(e,starts,bank):
    jobs=[dict(q=q,rep=i,id=j)for q,j in enumerate(read('train.json'))for i in range(N)]
    ss=make(e,jobs)
    prefixes=[]
    for s in ss:
        j=s['q'];c=starts[j]
        data=bank[j]
        assert c['q']==j and s['goal']==data['goal']and c['t']<=len(data['steps'])
        prefixes.append(data['steps'][:c['t']])
        s.update(words=set(re.findall(r'[a-z0-9]+',s['goal'].lower())),held=None,taken=set(),changed=set(),
                 placed=set(),value=0.,evidence=[],rows=[],score=0.,fallback=0,unaligned=0,tokens=0)
    for t in range(max(map(len,prefixes))):
        acts=[prefix[t]['act']if t<len(prefix)else None for prefix in prefixes]
        for s,act in zip(ss,acts,strict=True):
            if act:award(s,act)
        send(e,ss,acts)
    for s,h in zip(ss,prefixes,strict=True):
        assert s['steps']==h and not s['end']and not s['rows']and not s['score']
        s['cut']=len(h);s['pre']=level(s)
    for q in range(9):
        sc=ss[q*N:(q+1)*N]
        assert len({plain(e,s)for s in sc})==1
        assert sc[0]['pre']==max(0,starts[q]['stage']-1)
    return ss

def continuation(e,n,k,starts,bank):
    ss=starting(e,starts,bank)
    for offset in range(16):
        live=[i for i,s in enumerate(ss)if not s['end']and len(s['steps'])<16]
        if not live:break
        prompts={};seeds={};records={}
        for i in live:
            s=ss[i]
            assert s['cut']+offset==len(s['steps'])
            prompts[i]=plain(e,s)
            # Match by absolute step, not the number of actions after release.
            seeds[i]=332000000+n*1000000+s['q']*10000+s['rep']*1000+len(s['steps'])*4
        acts=[None]*len(ss)
        for retry in range(2):
            todo=[i for i in live if not acts[i]]
            if not todo:break
            param=[SamplingParams(temperature=.85,max_tokens=640,top_p=1.,top_k=-1,seed=seeds[i]+retry)for i in todo]
            replies=e.generate([prompts[i]for i in todo],param,label(k,n-1))
            for i,y in zip(todo,replies,strict=True):
                r=y.outputs[0];s=ss[i];s['tokens']+=len(r.token_ids)
                a,_=pick(r.text,s['menu'])
                if not a:continue
                acts[i]=a;body=segment(e.tok,r,a)
                if body:
                    p=list(y.prompt_token_ids);assert p==e.tokens(prompts[i])
                    records[i]=dict(p=p,m=[],y=body)
                else:s['unaligned']+=1
        for i in live:
            s=ss[i];ok=bool(acts[i])
            if not ok:
                acts[i]=random.Random(seeds[i]+2).choice(s['menu'])
                s['fallback']+=1
            old=s['value'];award(s,acts[i])
            if ok:s['score']+=s['value']-old
            if i in records:s['rows'].append(records[i])
        send(e,ss,acts)
    rows=[]
    for s in ss:
        a=starts[s['q']];end=level(s)
        assert len(s['steps'])==16 or s['end']
        rows.append(dict(q=s['q'],rep=s['rep'],stage=a['stage'],cut=a['t'],source=a['rep'],pre=s['pre'],
            end_level=end,strict=int(end==4),clean=int(end==4 and not s['fallback']),
            n=len(s['steps'])-a['t'],tokens=s['tokens'],fallback=s['fallback'],unaligned=s['unaligned'],
            actual=s['score'],reward=s['score'],rows=s['rows']))
    return rows

def generate(e,n):
    assert not Path('sealed').exists()and 1<=n<=ROUNDS
    if not out('teachers').exists():build(e)
    meta=read(out('teachers'))
    if not meta['allowed']:return
    for k in TRAIN:
        if path(k,n).is_file():continue
        guidekey='B'if k=='B'else 'P'
        prev=[read(out('stats'+guidekey+str(j)))for j in range(1,n)]
        starts=assignment(k,n,meta[guidekey]['choice'],prev)
        if n==1 and k!='R':
            # All four policies are exactly G4 at the first opening.
            rows=read(path('R',n))
            for s in rows:s['source']=starts[s['q']]['rep']
        else:rows=continuation(e,n,k,starts,read('routes'+guidekey+'.json'))
        if k=='S':
            for q in range(9):
                piece=rows[q*N:(q+1)*N]
                for v,r in zip(piece,shuffle(q,n),strict=True):v['reward']=piece[r]['actual']
        stats=summarize(rows,k,n)
        save(out('stats'+k+str(n)),stats)
        save(path(k,n),rows)
        z=grouped(stats)
        log('group',n,k,z['released'],z['mixed'],z['progress'],z['tokens'])

def evaluate(e):
    ARMS=arms()
    assert read('sealed')['models']==list(ARMS)
    data=read('cohort.json')
    os.environ['SEEDBLOCK']='356000000'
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
        job=read('job.json')
        if job=='check':evaluate(e)
        else:generate(e,job)
    finally:e.sim.close()
