"""Stage order and no-label inheritance, followed by sealed independent replay."""
from io328 import *
from statistics import mean
import subprocess
import cards

def run(script,sim=False):
    log('process',script)
    if script in ('learn','sample','encode'):
        while True:
            g=os.environ['CUDA_VISIBLE_DEVICES']
            assert g in list('01234567')
            free=int(subprocess.check_output(['nvidia-smi','-i',g,'--query-gpu=memory.free','--format=csv,noheader,nounits'],text=True))
            if free>=30000:break
            log('waiting',free);time.sleep(70)
    subprocess.run(['./simenv/bin/python' if sim else './runenv/bin/python','-Bu',script+'.py'],check=True)
def job(key,src,f,mode='plain',part='train',hint=None,using=None):
    return dict(key=key,src=src,families=f if isinstance(f,list) else [f],mode=mode,part=part,hint=hint,using=using)
def draw(jobs):
    tasks=[j for j in jobs if not out(j['key']).exists()]
    if tasks:
        save('request.json',dict(jobs=tasks))
        run('sample')
    assert all(out(j['key']).exists() for j in jobs)
def change(src,dst,key,mode='plain',ref=None,pair=None):
    return dict(src=weights(src),dst=weights(dst),mode=mode,data=str(out(key)),ref=str(out(ref)) if ref else None,pair=pair)
def update(jobs):
    todo=[j for j in jobs if not (Path(j['dst'])/'stats.json').exists()]
    if todo:
        assert not Path('sealed').exists()
        save('request.json',dict(jobs=todo))
        run('learn')
    for j in jobs:
        s=read(Path(j['dst'])/'stats.json')
        log('updated',j['dst'],s['active'],s['update'],s['teaching']['count'],s['mean_kl'])
def compare(a,b):
    # Identity of sampled policies requires an identical optimizer lineage, not just the visible weights.
    s=read(Path(weights(b))/'stats.json')
    return s['teaching']['scale']==0 or not s['update']
def memo(slot,stage,origin):
    return job('notes'+str(stage),slot,stage,'digest',using=origin)
def other(slot,stage):
    index=str(stage)
    if not out('lookup'+index).exists():
        save('request.json',dict(stage=stage));run('encode')
    items=[job('g'+index,slot,stage,'guided'),job('f'+index,slot,stage,'reference')]
    if stage<3:items.append(memo(slot,stage,'g'+index))
    return items,change(slot,'k'+index,'g'+index,'comp','f'+index)

def decision(pair,old):
    pre,post=pair
    rules=[cards.fast(read(out(x)),exclude=old) for x in ('x2','y2' if pre[1]!=pre[0] else 'x2')]
    todo=[];cache={};names={}
    def ev(key,source,fs,part='theta',rule=None):
        what=(source,tuple(fs),part,(rule or {}).get('key'))
        if what not in cache:
            todo.append(job(key,source,fs,'check',part,hint=rule))
            cache[what]=key
        names[key]=cache[what]
    for i in range(2):
        ev('pre'+str(i),pre[i],[1,2])
        ev('post'+str(i),post[i],[0,1,2])
        for j,rule in enumerate([None]+rules):ev('h'+str(i)+str(j),post[i],[0,1,2],'cards',rule)
    draw(todo)
    def scores(key,f):
        v=[x['reward'] for x in read(out(names[key])) if x['f']==f]
        assert v
        return v
    def diff(stage,f):
        return [x-y for x,y in zip(scores(stage+'1',f),scores(stage+'0',f),strict=True)]
    c=diff('post',2)
    assert len(c)==2
    retain=[mean(diff('post',f)) for f in range(2)]
    take=int(min(c)>1e-8 and min(retain)>=-1e-8)
    vals=[[mean(mean(scores('h'+str(i)+str(j),f)) for f in range(3)) for j in range(3)] for i in range(2)]
    u=[min(row[j]-row[0] for row in vals) for j in (1,2)]
    winner=0 if u[0]+1e-8>=u[1] else 1
    winner=winner if u[winner]>1e-8 else None
    selected=rules[winner] if winner is not None else None
    summary=dict(old=old,policy=take,proposal=winner,rules=rules,values=vals,lower=u,immediate=mean(diff('pre',1)),
           prior=mean(diff('pre',2)),after=c,retain=retain,
           improvement=mean(c)-mean(diff('pre',2)),dedup=names,
           coverage={q:sum(e['trigger'] for e in read(out(n))) for q,n in names.items() if q.startswith('h')})
    save(out('decision'),summary)
    log('selection',take,winner,c,retain,u)
    return take,selected

def learn():
    draw([job('x0','base',0),memo('base',0,'x0')])
    update([change('base','a','x0')])
    old=cards.fast(read(out('x0')))
    log('fast',old and old['key'])
    save(out('old'),old)
    extra,k1=other('a',1)
    draw([job('x1','a',1,hint=old)]+extra)
    bjobs=[change('a','r1','x1',pair='b')]
    if old:bjobs.append(change('a','m1','x1','guided',pair='b'))
    update(bjobs+[k1])
    same=not old or compare('r1','m1')
    b=['r1','r1' if same else 'm1']
    extra,k2=other('k1',2)
    draw([job('x2','r1',2)]+([] if same else [job('y2','m1',2)])+extra)
    cjobs=[change('r1','r2','x2')]
    if not same:cjobs.append(change('m1','m2','y2'))
    update(cjobs+[k2])
    c=['r2','r2' if same else 'm2']
    take,h=decision((b,c),old)
    extra,k3=other('k2',3)
    draw([job('x3','r2',3,hint=h if not take else None)]+([job('y3',c[take],3,hint=h)] if take else [])+extra)
    djobs=[change('r2','r3','x3',pair='d')]
    if take or h:
        djobs.append(change(c[take],'m3','y3' if take else 'x3','guided' if h else 'plain',pair=None if take else 'd'))
    update(djobs+[k3])
    end='m3' if take or (h and not compare('r3','m3')) else 'r3'
    paths=dict(R=['a','r1','r2','r3'],K=['a','k1','k2','k3'],M=['a',b[take],c[take],end],base='base')
    save(out('paths'),paths)
    save('sealed',dict(at=time.time(),paths=paths))
    log('frozen',paths)

def evaluate():
    paths=read(out('paths'))
    assert read('sealed')['paths']==paths
    manifest={'base':set(range(5))}
    for key in 'RKM':
        for i,ck in enumerate(paths[key]):
            manifest.setdefault(ck,set()).update(range(5) if i==3 else [i])
    # Separate batches of at most 8 problems, resume already completed batches.
    batches={};todo=[]
    for ck,fs in manifest.items():
        groups=sorted(fs)
        batches[ck]=[]
        for n in range(0,len(groups),2):
            label='eval_'+ck+'_'+str(n)
            todo.append(job(label,ck,groups[n:n+2],'test','test'))
            batches[ck].append(label)
    if not Path('evaluated').exists():
        draw(todo)
        save(out('eval'),{ck:[x for l in v for x in read(out(l))] for ck,v in batches.items()})
        save('evaluated',dict(at=time.time(),models=len(batches)))
    if not out('score').exists():run('score',sim=True)
    run('summarize')
    log('complete')
if __name__=='__main__':
    assert Path('prepared').exists()
    os.environ.update(VLLM_NO_USAGE_STATS='1',DO_NOT_TRACK='1',VLLM_ENABLE_V1_MULTIPROCESSING='0',
        VLLM_USE_V1='1', VLLM_HOST_IP='127.0.0.1', VLLM_PORT=str(44780+int(os.environ['CUDA_VISIBLE_DEVICES'])),
        VLLM_CACHE_ROOT=str(Path('cache/engine').resolve()), VLLM_CONFIG_ROOT=str(Path('cache/cfg').resolve()))
    if not Path('sealed').exists():learn()
    evaluate()
