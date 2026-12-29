"""Check support before fitting. Freeze all adapters before opening development."""
from io328 import *
import subprocess
from progress import summarize,compare
os.environ.update(VLLM_NO_USAGE_STATS='1',DO_NOT_TRACK='1',VLLM_ENABLE_V1_MULTIPROCESSING='0',
    VLLM_USE_V1='1',VLLM_HOST_IP='127.0.0.1',VLLM_PORT=str(44800+int(os.environ['CUDA_VISIBLE_DEVICES'])),
    VLLM_CACHE_ROOT=str(Path('cache/engine').resolve()), VLLM_CONFIG_ROOT=str(Path('cache/cfg').resolve()))

def run(script):
    gpu=os.environ['CUDA_VISIBLE_DEVICES']
    assert gpu in list('01234567')
    while True:
        free=int(subprocess.check_output(['nvidia-smi','-i',gpu,'--query-gpu=memory.free',
                 '--format=csv,noheader,nounits'],text=True))
        if free>=30000:break
        log('waiting',free)
        time.sleep(65)
    log('launch',script,free)
    subprocess.run(['./runenv/bin/python','-Bu',script+'.py'],check=True)

def rooms(group):
    keys=[x.split('/')[0].split('-')[-1] for x in read('parts.json')[group]]
    return [sorted(set(keys)).index(k) for k in keys]

def prepare():
    if not out('cost').exists():run('sample')
    choices=read(out('choices'))
    results=read(out('forks'))
    assert len(results)==len(choices)
    summary,counts=summarize(results,rooms('train'))
    log('support',summary)
    report=dict(train_groups=rooms('train'),gather=read(out('paths')),pairs=results,
                support=summary,cost=read(out('cost')))
    for k in ('T','P'):
        rows=[]
        for d,z in zip(choices,results,strict=True):
            assert all(z[j]==d[j] for j in ('idx','q','t','rep','stage'))
            if z['choice']=='abstain':continue
            y,b=d['y'],d['z']
            if k=='P' and z['choice']=='student':y,b=b,y
            rows.append(dict(q=str(d['q']),p=d['p'],y=y,z=b,w=1/counts[d['q']]))
        save(out(k),rows)
    save(out('support'),report)
    return report

def train():
    keys=['T','P']
    jobs=[dict(src=weights('r3'),dst=weights(k),data=str(out(k))) for k in keys
          if not (Path(weights(k))/'stats.json').exists()]
    if jobs:
        save('request.json',dict(jobs=jobs,anchors=str(out('anchors')),steps=4))
        run('update')
    stats={k:read(Path(weights(k))/'stats.json') for k in keys}
    net={'N':'r3',**{k:k if stats[k]['changed_tensors'] else 'r3' for k in keys}}
    save('sealed',net)
    log('sealed',net)

def main():
    if not Path('sealed').exists():
        report=prepare()
        if not report['support']['advance']:
            save(out('report'),report)
            log('stop','coverage')
            return
        train()
    report=read(out('support'))
    report['updates']={k:read(Path(weights(k))/'stats.json') for k in ('T','P')}
    net=read('sealed')
    if any(not out('review'+k).exists() for k in net.values()):run('sample')
    dev={a:[{k:v for k,v in x.items() if k!='steps'} for x in read(out('review'+s))] for a,s in net.items()}
    report.update(dev=dev,review=compare(dev),dev_groups=rooms('dev'))
    save(out('report'),report)
    log('complete',report['review'])

if __name__=='__main__':main()
