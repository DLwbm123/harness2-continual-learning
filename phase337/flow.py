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
def setup():
    os.environ.update(VLLM_NO_USAGE_STATS='1',DO_NOT_TRACK='1',VLLM_ENABLE_V1_MULTIPROCESSING='0',
        VLLM_USE_V1='1', VLLM_HOST_IP='127.0.0.1', VLLM_PORT=str(44910+int(os.environ['CUDA_VISIBLE_DEVICES'])),
        VLLM_CACHE_ROOT=str(Path('cache/engine').resolve()), VLLM_CONFIG_ROOT=str(Path('cache/cfg').resolve()))

def train():
    # Complete the deferred card compression for stage D using the original sampling point.
    draw([job('notes3','k2',3,'digest',using='g3')])
    if not out('lookup4').exists():
        save('request.json',dict(stage=4))
        run('encode')
    assert len(read(out('lookup4')))==9
    draw([job('x4','r3',4),job('g4','k3',4,'guided'),job('f4','k3',4,'reference')])
    update([change('r3','n4','x4'),change('k3','k4','g4','comp','f4')])
    paths={'a':'a','r3':'r3','k3':'k3'}
    for tag,net,src in [('N','n4','r3'),('K','k4','k3')]:
        changed=read(Path(weights(net))/'stats.json')['changed_tensors']
        paths[tag]=net if changed else src
    for key in ('U','R','P','C','J'):paths[key]='r3'
    save('sealed',dict(paths=paths,at=time.time()))
    log('sealed',paths)

def files(tag):
    return [out('eval_'+tag+'_'+str(f)+'_'+str(n)) for f in ([0] if tag in ('a','r3','k3') else [0,4])
              for n in range(0,(8 if f==0 else 12),8)]

def main():
    setup()
    if not Path('sealed').exists():train()
    tags=read('sealed')['paths']
    if not Path('evaluated').exists():
        if any(not f.exists() for tag in tags for f in files(tag)):run('sample')
        records={}; usage={}
        for tag in tags:
            parts=[read(f) for f in files(tag)]
            rows=[r for packet in parts for r in packet['episodes']]
            assert len(rows)==(8 if tag in ('a','r3','k3') else 20)
            records[tag]=rows
            usage[tag]={key:[sum(p[key][i] for p in parts) for i in range(2)] for key in ('planner','solver')}
            usage[tag].update({k:sum(x[k] for x in rows) for k in ('fallback','projected','offered','chosen')})
            usage[tag]['turns']=sum(len(x['acts']) for x in rows)
        save(out('eval'),records)
        save(out('usage'),usage)
        save('evaluated',dict(at=time.time(),n=sum(map(len,records.values()))))
    if not out('score').exists():run('score',sim=True)
    from analyze import analyze
    scores=read(out('score'))
    stats={}
    for key in ('n4','k4'):
        x=read(Path(weights(key))/'stats.json')
        stats[key]={k:x[k] for k in ('active','tokens','update','changed_tensors','mean_kl')}
        stats[key]['decisions']=[dict(con=z['con'],tie=z['tie']) for z in x.get('gates',[])]
    save(out('report'),dict(scores=scores,summary=analyze(scores),usage=read(out('usage')),training=stats))
    log('complete')

if __name__=='__main__':main()
