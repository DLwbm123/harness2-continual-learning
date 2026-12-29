"""Student trajectories, paired development and the predeclared from-start check."""
from io328 import *
import devices
from turns import batch,replay
from roll import Actor,make,develop
from prepare import held,form
from panel import strict,training

def run(e,key,items,net,project,train,seed):
    if out(key).is_file():return
    rows=[]
    for i in range(0,len(items),8):
        path=out(key+'_'+str(i))
        if not path.exists():
            save(path,batch(e,items[i:i+8],net,project,train,form(),seed))
        rows+=read(path)
        log('checked',key,len(rows),sum(x['ok'] for x in rows),e.cost)
    save(out(key),rows)

def full(e):
    part=read('parts.json')['dev']
    nets=read('sealed')
    assert set(nets)=={'N','F','S'}
    goals=[s['goal'] for s in make(e,[dict(q=q,id=id_,rep=0) for q,id_ in enumerate(part)])]
    results={}
    for k,net in nets.items():
        if not out('review'+net).exists():develop(e,net,part)
        results[k]=[]
        for x in read(out('review'+net)):
            h=strict(goals[x['q']],x['steps'])
            assert h['both']==int(x['level'][1]>=2)
            results[k].append(dict(h,q=x['q'],rep=x['rep'],invalid=x['invalid'],length=x['length']))
    save(out('full'),results)

def main():
    e=Actor()
    e.cost=[0,0]
    try:
        if not Path('sealed').exists():
            j=read('request.json')
            r=j['round']
            run(e,'take'+str(r),training(),j['net'],False,True,8100000+100000*r)
        elif Path('full').exists():full(e)
        else:
            items=[dict(s,rep=k) for s in held('dev') if not s['rep'] for k in range(3)]
            assert len(items)==24
            for k,net in dict(read('sealed'),G='r3').items():
                run(e,'dev'+k,items,net,k=='G',False,8700000)
    finally:e.sim.close()

if __name__=='__main__':main()
