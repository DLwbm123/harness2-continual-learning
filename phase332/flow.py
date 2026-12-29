"""Check support before fitting. Freeze all adapters before opening development."""
from io328 import *
import subprocess
from prepare import select,check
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


def readgroup(prefix,keys):
    if not all(out(prefix+k).exists() for k in keys):run('sample')
    return {k:read(out(prefix+k)) for k in keys}

def clean(rows):
    return {k:[{key:v for key,v in z.items() if key not in ('steps','rows')} for z in a] for k,a in rows.items()}

def teach(good,counts):
    for k,field in [('F','y'),('C','c')]:
        rows=[]
        for z in good:
            q=z['q']
            for row in z['rows']:
                rows.append(dict(q=str(q),p=row['p'],y=row[field],w=1/(counts[q]*len(z['rows']))))
        save(out(k),rows)
    jobs=[dict(src=weights('r3'),dst=weights(k),data=str(out(k))) for k in ('F','C')
          if not (Path(weights(k))/'stats.json').exists()]
    if jobs:
        save('request.json',dict(jobs=jobs,anchors=str(out('anchors')),steps=8))
        run('update')
    nets={'N':'r3'}
    for k in ('F','C'):
        stats=read(Path(weights(k))/'stats.json')
        nets[k]=k if stats['changed_tensors'] else 'r3'
    save('sealed',nets)
    log('sealed',nets)

def main():
    if not Path('sealed').exists():
        data=readgroup('fit','NG')
        fit,good,counts=select(data)
        log('support',fit)
        report=dict(fit=fit,sources=clean(data))
        if not fit['advance']:
            save(out('report'),report)
            return
        save(out('support'),report)
        teach(good,counts)
    report=read(out('support'))
    report['updates']={k:read(Path(weights(k))/'stats.json') for k in ('F','C')}
    dev=clean(readgroup('dev','NFC'))
    review=check(dev)
    report.update(dev=dev,review=review)
    log('review',review)
    if review['advance']:
        nets=read('sealed')
        save('full',True)
        if any(not out('review'+k).exists() for k in nets.values()):run('sample')
        runs=clean({k:read(out('review'+net)) for k,net in nets.items()})
        panel={k:dict(both=sum(v['level'][1]==2 for v in a),first=sum(v['level'][1]>0 for v in a))
               for k,a in runs.items()}
        c=panel['C']
        report.update(full=runs,counts=panel,advance=all(c['both']-panel[k]['both']>=2 and
                      c['first']>=panel[k]['first'] for k in ('N','F')))
        log('complete',panel,report['advance'])
    save(out('report'),report)

if __name__=='__main__':main()
