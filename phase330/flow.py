"""Consolidate without prompts, learn E on policy, seal, evaluate, replay."""
from io328 import *
import subprocess
import os
os.environ.update(VLLM_NO_USAGE_STATS='1',DO_NOT_TRACK='1',VLLM_ENABLE_V1_MULTIPROCESSING='0',
    VLLM_USE_V1='1',VLLM_HOST_IP='127.0.0.1',VLLM_PORT=str(44800+int(os.environ['CUDA_VISIBLE_DEVICES'])),
    VLLM_CACHE_ROOT=str(Path('cache/engine').resolve()), VLLM_CONFIG_ROOT=str(Path('cache/cfg').resolve()))
def run(script,sim=False):
    log('process',script)
    if script in ('learn','sample','update'):
        gpu=os.environ['CUDA_VISIBLE_DEVICES']
        assert gpu in list('01234567')
        while True:
            free=int(subprocess.check_output(['nvidia-smi','-i',gpu,'--query-gpu=memory.free','--format=csv,noheader,nounits'],text=True))
            if free>=30000:break
            log('waiting',free);time.sleep(65)
    subprocess.run(['./simenv/bin/python' if sim else './runenv/bin/python','-Bu',script+'.py'],check=True)
def stats(k):return read(Path(weights(k))/'stats.json')
def update(jobs,teach=False):
    todos=[j for j in jobs if not (Path(j['dst'])/'stats.json').exists()]
    if not todos:return
    assert not Path('sealed').exists()
    save('request.json',dict(jobs=todos,anchors=str(out('anchors')),steps=4))
    run('update' if teach else 'learn')
    for j in todos:
        s=read(Path(j['dst'])/'stats.json')
        log('updated',j['dst'],s['changed_tensors'],s['mean_kl'],s.get('active'),s.get('updates'))
def draw(jobs):
    todo=[j for j in jobs if not out(j['key']).exists()]
    if todo:
        save('request.json',dict(jobs=todo));run('sample')
    assert all(out(j['key']).is_file() for j in jobs)
def distinct(d):return list(dict.fromkeys(d.values()))
def train():
    update([dict(src=weights('r3'),dst=weights(k),data=str(out(k))) for k in 'UH'],True)
    before=dict(R='r3')
    for k in 'UH':before[k]=k if stats(k)['changed_tensors'] else 'r3'
    sources=distinct(before)
    draw([dict(key='learn'+s,src=s,families=[4],mode='plain',part='train') for s in sources])
    update([dict(src=weights(s),dst=weights(s+'n'),mode='plain',data=str(out('learn'+s))) for s in sources])
    after={arm:s+'n' if stats(s+'n')['changed_tensors'] else s for arm,s in before.items()}
    paths=dict(before=before,after=after)
    save(out('paths'),paths)
    save('sealed',dict(paths=paths,at=time.time()))
    log('frozen',paths)
def evaluate():
    d=read('sealed')['paths']
    checkpoints=list(dict.fromkeys(distinct(d['before'])+distinct(d['after'])))
    if not Path('evaluated').is_file():
        jobs=[dict(key='eval_'+s+str(t),src=s,part='test',families=fg,mode='test')
              for s in checkpoints for t,fg in enumerate(([0,1],[4]))]
        draw(jobs)
        save(out('eval'),{s:[r for t in range(2) for r in read(out('eval_'+s+str(t)))] for s in checkpoints})
        save('evaluated',dict(at=time.time()))
    if not out('score').exists():run('score',sim=True)
    run('analyze')
if __name__=='__main__':
    if not Path('sealed').exists():train()
    evaluate()
    log('complete')
