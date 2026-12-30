"""One inference process at a time, followed by one original policy update."""
from io328 import *
import subprocess
from time import monotonic as now
os.environ.update(VLLM_NO_USAGE_STATS='1',DO_NOT_TRACK='1',VLLM_ENABLE_V1_MULTIPROCESSING='0',
    VLLM_USE_V1='1',VLLM_HOST_IP='127.0.0.1',VLLM_PORT=str(44940+int(os.environ['CUDA_VISIBLE_DEVICES'])),
    VLLM_CACHE_ROOT=str(Path('cache/engine').resolve()),VLLM_CONFIG_ROOT=str(Path('cache/cfg').resolve()))

def run(tag,name,wide=False):
    gpu=os.environ['CUDA_VISIBLE_DEVICES']
    assert gpu in list('01234567')
    while True:
        free=int(subprocess.check_output(['nvidia-smi','-i',gpu,'--query-gpu=memory.free',
                 '--format=csv,noheader,nounits'],text=True))
        if free>=46000:break
        log('waiting',free)
        time.sleep(83)
    log('launch',tag,free)
    env=dict(os.environ,PARALLEL='96' if wide else '8',BUFFER_MIB='16384' if wide else '3584',
             BATCH_MAX='8192' if wide else '4096')
    t=now()
    subprocess.run(['./runenv/bin/python','-Bu',name+'.py'],check=True,env=env)
    save(out('time'+tag),now()-t)

def main():
    if not out('old').is_file():run('small','sample')
    if not out('live').is_file():run('large','sample',True)
    path=Path('output/entrytrial')
    if not (path/'stats.json').is_file():
        save('request.json',dict(jobs=[dict(src=weights('r3'),dst=str(path),data=str(out('batch')),mode='plain')]))
        run('step','learn')
    z=read(path/'stats.json')
    x={k:read(out(k)) for k in ('prior','old','wide','live','timesmall','timelarge','timestep')}
    cycle=x['timelarge']-sum(v['seconds'] for v in x['wide']['bench'])+x['timestep']
    assert cycle>x['live']['wall']
    x['step']=z
    x['estimate']=dict(seconds=cycle,cycles_per_day=86400/cycle,
                       hours_100=100*cycle/3600,cycles_reserving_20pct=int(.8*86400/cycle),
                       hours_100_hot=100*(x['live']['wall']+z['group_seconds'])/3600)
    save(out('report'),x)
    log('complete',z['active'],x['estimate'])
if __name__=='__main__':main()
