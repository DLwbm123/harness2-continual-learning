"""Check support before fitting. Freeze all adapters before opening development."""
from io328 import *
import subprocess
from panel import examples,review,evaluate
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



def clean(rows):
    return [{k:v for k,v in r.items() if k not in ('steps','rows')} for r in rows]

def train():
    net='r3'
    for i,dst in enumerate(('a','b')):
        path=out('take'+str(i))
        if not path.exists():
            save('request.json',dict(round=i,net=net))
            run('sample')
        rows=examples(read(path))
        data=out('rows'+str(i))
        save(data,rows)
        stats=Path(weights(dst))/'stats.json'
        if not stats.exists():
            save('request.json',dict(src=weights(net),base=weights('r3'),dst=weights(dst),data=str(data),
                                     anchors=str(out('anchors')),steps=4))
            run('update')
        result=read(stats)
        log('learned',dst,len(rows),result['updates'],result['mean_kl'],result['changed_tensors'])
        if result['changed_tensors']:net=dst
    save('sealed',dict(N='r3',F='F',S=net))

def main():
    if not Path('sealed').exists():train()
    report=dict(sampling=[clean(read(out('take'+str(i)))) for i in range(2)],
                updates=[read(Path(weights(k))/'stats.json') for k in 'ab'])
    if not all(out('dev'+k).exists() for k in 'NFSG'):run('sample')
    dev={k:clean(read(out('dev'+k))) for k in 'NFSG'}
    result=review(dev)
    log('review',result)
    report.update(dev=dev,review=result)
    save(out('panel'),report)
    if result['advance']:
        save('full',True)
        if not out('full').exists():run('sample')
        runs=read(out('full'))
        report.update(full=runs,final=evaluate(runs,result))
        log('fromstart',report['final'])
    save(out('report'),report)

if __name__=='__main__':main()
