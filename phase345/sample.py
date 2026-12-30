"""Generate genuine student responses, play paired continuations and test frozen policies."""
from io328 import *
import devices
from engine import Actor
from pairing import ARMS,NSEED,STEPS,alternative,audit,judge
from ledger import progress
from roll import make,send,decode,plain

def restore(e,items):
    ids=read('train.json')
    ss=make(e,[dict(id=ids[v['q']],q=v['q'],rep=i) for i,v in enumerate(items)])
    for k in range(max(len(x['prefix']) for x in items)):
        send(e,ss,[x['prefix'][k]['act'] if k<len(x['prefix']) else None for x in items])
    for x,s in zip(items,ss,strict=True):
        assert x['prefix']==s['steps'] and not s['end']
        assert x['goal']==s['goal'] and x['menu']==s['menu']
        assert x['best'] in s['menu']
    return ss

def augmented(e,p,cmd):
    mark='Based on all the information, first think step-by-step'
    assert p.count(mark)==1
    return e.tokens(p.replace(mark,'For this step, intend to execute this legal command: '+cmd+'.\n'+mark))

def natural(e,model,states,learn):
    result=[]
    questions=[]
    # Every input must have been replayed at this exact state in the preceding run.
    if learn:
        index=set()
        for v in read(out('rowsM')):
            t=e.tok.decode(v['y'][-v['width']:],skip_special_tokens=True,clean_up_tokenization_spaces=False).strip()
            index.add((v['q'],tuple(v['p']),t))
        assert len(index)==118
    for i in range(0,len(states),20):
        block=states[i:i+20]
        st=restore(e,block)
        req=[]
        for x,s in zip(block,st,strict=True):
            p=plain(e,s)
            if learn:
                for a in x['accepted']:assert (x['q'],tuple(e.tokens(p)),a) in index
            questions.append(p)
            for k in range(4):
                seed=(170000000 if learn else 172000000)+x['idx']*1000+k*10
                req.append((s,p,seed,learn))
        outputs=decode(e,model,req)
        for j,x in enumerate(block):
            answers=outputs[4*j:4*j+4]
            assert len(answers)==4
            result.append([dict(a=z[0],y=z[1]) if z else dict(a=None,y=None) for z in answers])
    return questions,result

def forks(e,items):
    # A pair differs by one executed command. Later transitions get the same seed at the same step.
    lanes=[x for x in items for _ in range(2*NSEED)]
    ss=restore(e,lanes)
    assert len(ss)<=72
    halted={}
    score=[[] for s in ss]
    for t in range(STEPS):
        acts=[None]*len(lanes)
        if t==0:
            for i,v in enumerate(lanes):
                ai=v['best'] if i%2==0 else v['other']
                assert ai in ss[i]['menu'] and v['other'] not in v['accepted']
                acts[i]=ai
        else:
            req=[];which=[]
            for i,(x,s) in enumerate(zip(lanes,ss,strict=True)):
                if s['end'] or i//2 in halted:continue
                seed=171000000+x['idx']*1000+((i//2)%NSEED)*100+t*5
                req.append((s,plain(e,s),seed,False))
                which.append(i)
            if req:
                for i,v in zip(which,decode(e,'n4',req),strict=True):
                    if not v:halted.setdefault(i//2,t)
                    else:acts[i]=v[0]
            for pair in halted:
                acts[pair*2]=acts[pair*2+1]=None
        if any(acts):send(e,ss,acts)
        for i,(x,s) in enumerate(zip(lanes,ss,strict=True)):
            score[i].append(progress(s['steps'],x['word'],x['dst'])['value'])
    data=[]
    for j,x in enumerate(items):
        by=[]
        for k in range(NSEED):
            pair=NSEED*j+k
            by.append(dict(invalid=halted.get(pair),v=score[2*pair:2*pair+2]))
        data.append(by)
    return data

def prepare(e):
    assert not Path('sealed').exists()
    e.cost=[0,0]
    states=read('cases.json')
    ps,replies=natural(e,'n4',states,True)
    sampled=list(e.cost)
    rows=[]
    for x,reps,p in zip(states,replies,ps,strict=True):
        z=alternative(x,reps)
        if not z:continue
        a=z['a']
        y=z['y']
        text=e.tok.decode(y,skip_special_tokens=True,clean_up_tokenization_spaces=False)
        assert 'Action:' in text and text.rstrip().endswith(a)
        width=len(e.tokens(text.rsplit('Action:',1)[0]))
        r=dict(x,other=a,p=e.tokens(p),hi=augmented(e,p,x['best']),lo=augmented(e,p,a),y=y,pre=width)
        assert max(len(r[k]) for k in ('p','hi','lo'))+len(y)<=20480
        rows.append(r)
    log('possible',len(rows),'student',sampled)
    groups=[]
    for j in range(0,len(rows),12):
        groups.extend(forks(e,rows[j:j+12]))
        log('forks',len(groups),e.cost)
    public=[];keep=[];private=[]
    for x,obs in zip(rows,groups,strict=True):
        decision=judge(obs)
        uid={k:x[k] for k in ('idx','q','room','new','side')}
        public.append(dict(uid,**decision,probes=obs))
        private.append(dict(row=x,data=obs))
        if decision['keep']:
            keep.append(dict(uid,delta=decision['delta'],**{k:x[k] for k in ('p','hi','lo','y','pre')}))
    z=audit(states,replies,public,keep)
    save(out('examples'),keep)
    save(out('raw'),dict(items=private,replies=replies))
    save(out('decision'),dict(z,cost=e.cost,sampling=sampled))
    log('selected',len(keep),z['parents'],z['rooms'],z['ready'])

def evaluate(e):
    assert read('sealed')['models']==list(ARMS)
    states=read('cases.json')
    items=[(4,q,s,k) for q,s in enumerate(read('train.json')) for k in range(8)]
    assert len(items)==72
    for net in ARMS:
        file=out('probe'+net)
        if not file.is_file():
            e.cost=[0,0]
            _,rr=natural(e,net,states,False)
            save(file,dict(cost=e.cost,actions=[[v['a'] for v in group] for group in rr]))
        file=out('test'+net)
        if not file.is_file():
            os.environ['SEEDBLOCK']='173000000'
            raw=e.play(items,net,'plain')
            assert len(raw)==len(items) and all((v['q'],v['rep'],v['f'])==(q,rep,f)
                   and not v['trigger'] and all(not row['m'] for row in v['rows'])
                   for v,(f,q,_,rep) in zip(raw,items,strict=True))
            save(file,raw)
        log('checked',net)

def main():
    job=read('job.json')
    actor=Actor()
    try:
        if job=='prepare':prepare(actor)
        else:
            assert job=='check'
            evaluate(actor)
    finally:actor.sim.close()

if __name__=='__main__':main()
