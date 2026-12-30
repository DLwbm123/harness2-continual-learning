"""Inference timing with fixed prompts, then live policy rollouts."""
from io328 import *
import devices
from engine import Actor,SamplingParams
import torch
from time import monotonic as now

def inference(e,ids,n):
    torch.cuda.synchronize()
    start=now()
    total=0
    batch=[]
    for i in range(0,len(ids),n):
        block=ids[i:i+n]
        req=[dict(prompt_token_ids=v) for v in block]
        cfg=[SamplingParams(temperature=.85,max_tokens=640,top_p=1.,top_k=-1,seed=22600000+i+j) for j in range(len(block))]
        outs=e.generate(req,cfg,'r3')
        assert len(outs)==len(block)
        count=sum(len(x.outputs[0].token_ids) for x in outs)
        assert count>0
        total+=count
        batch.append(count)
        if len(ids)>64 and (i+len(block))%64==0:log('measured',n,i+len(block),total)
    torch.cuda.synchronize()
    seconds=now()-start
    return dict(n=n,requests=len(ids),prompt=sum(map(len,ids)),tokens=total,seconds=seconds,
                tps=total/seconds,rps=len(ids)/seconds,batches=batch)

def train(e,n):
    ids=read('train.json')
    items=[(f,8*f+2*q+g,name,rep) for g in (0,1) for q in range(4) for f,group in enumerate(ids)
              for name in [group[q]] for rep in range(4)]
    assert len(items)==128
    generate=e.generate;send=e.sim.send
    timing=dict(start=0.,step=0.,decode=0.)
    def timed(key,fn,*args,**kw):
        t=now()
        ans=fn(*args,**kw)
        timing[key]+=now()-t
        return ans
    e.sim.send=lambda key,*args,**kw:timed(key,send,key,*args,**kw)
    e.generate=lambda *args,**kw:timed('decode',generate,*args,**kw)
    e.model.reset_prefix_cache()
    torch.cuda.synchronize()
    start=now()
    rows=[]
    for i in range(0,len(items),n):
        rows+=e.play(items[i:i+n],'r3','plain')
        log('rollouts',len(rows),sum(x['tokens'] for x in rows))
    assert len(rows)==128 and len({(x['q'],x['rep']) for x in rows})==128
    torch.cuda.synchronize()
    elapsed=now()-start
    save(out('batch'),rows)
    tokens=sum(x['tokens'] for x in rows)
    result=dict(n=n,episodes=len(rows),groups=32,wall=elapsed,write=now()-start-elapsed,
                tokens=tokens,decode_tokens_per_second=tokens/timing['decode'],tps=tokens/elapsed,
                steps=sum(x['n'] for x in rows),calls=sum(x['tries'] for x in rows),
                fallbacks=sum(x['fallback'] for x in rows),unaligned=sum(x['unaligned'] for x in rows),
                timing=timing,other=elapsed-sum(timing.values()))
    save(out('live'),result)
    log('cycle',result)

def main():
    wide=int(os.environ['PARALLEL'])>8
    name='wide' if wide else 'old'
    p=read('prompts.json')
    t=now()
    e=Actor()
    try:
        startup=now()-t
        warm=inference(e,p['warm'],8)
        log('warm',name,warm['seconds'])
        if not out(name).exists():
            bench=[]
            for n in ([8,32,64,96] if wide else [8]):
                result=e.model.reset_prefix_cache()
                assert result is not False
                entry=inference(e,p['fixed'],n)
                bench.append(entry)
                log('timed',n,round(entry['seconds'],1),round(entry['tps'],2))
            best=min(bench,key=lambda x:x['seconds'])['n']
            save(out(name),dict(startup=startup,warm=warm,bench=bench,best=best,reset_called=True))
        if wide and not out('live').is_file():train(e,read(out(name))['best'])
    finally:e.sim.close()

if __name__=='__main__':main()
