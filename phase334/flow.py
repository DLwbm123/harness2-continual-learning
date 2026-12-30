"""Check support before fitting. Freeze all adapters before opening development."""
from io328 import *
import subprocess
from analyze import compare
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




def evaluate(full):
    key='full' if full else 'dev'
    if not all(out(key+k).exists() for k in 'NUL'):run('sample')
    groups={k:read(out(key+k)) for k in 'NUL'}
    for v in groups.values():
        for x in v['rows']:
            assert len(x['goals'])==x['n']
            x.pop('steps')
            g=x.pop('goal')
            y=x.pop('goals')
            if not full:
                from prepare import form
                x['exact']=int(y[0].lower()==form().format(g.split()[2],g.split()[-1].rstrip('.')))
    return groups,compare(groups,full)

def main():
    stats=Path(weights('l'))/'stats.json'
    if not stats.exists():
        assert not Path('sealed').exists()
        run('update')
    if not Path('sealed').exists():save('sealed',dict(at=time.time()))
    dev,h=evaluate(False)
    log('review',h)
    report=dict(dev=dev,dev_summary=h,fit=read(stats))
    save(out('panel'),report)
    if h['passed']:
        save('full',True)
        full,g=evaluate(True)
        log('fromstart',g)
        report.update(full=full,full_summary=g)
    save(out('report'),report)

if __name__=='__main__':main()
