"""Fresh on-policy sampling followed by sealed unassisted training checks."""
from io328 import *
import devices
from engine import Actor
from measure import ARMS,TRAIN,training_data

def learn_batch(e,iteration):
    assert iteration in range(1,5) and not Path('sealed').exists()
    os.environ['SEEDBLOCK']=str(230000000+iteration*1000000)
    jobs=[(4,q,v,j)for q,v in enumerate(read('train.json')) for j in range(4)]
    assert len(jobs)==36
    for mode in (['G']if iteration==1 else TRAIN):
        model='Y'if iteration==1 else mode+str(iteration-1)
        file=training_data(mode,iteration)
        if not file.exists():save(file,e.play(jobs,model,'plain'))
        data=read(file)
        assert len(data)==36 and all(z['f']==4 and (z['q'],z['rep'])==(j[1],j[3]) and not z['trigger']
                  and len(z['rows'])+z['fallback']+z['unaligned']==z['n']
                  and not any(x['m']for x in z['rows'])for z,j in zip(data,jobs,strict=True))
        log('sampled',iteration,mode,sum(z['n']for z in data))
def evaluate(e):
    assert read('sealed')['models']==list(ARMS)
    data=read('cohort.json')
    os.environ['SEEDBLOCK']='236000000'
    for tag in ARMS:
        for panel,fs in [('new',(4,)),('old',(0,1,2,3))]:
            path=out(panel+tag)
            if path.exists():continue
            jobs=[(f,q,x,r)for f in fs for q,x in enumerate(data[f])for r in range(8 if f in (0,4) else 4)]
            result=e.play(jobs,tag,'plain')
            assert len(result)==(72 if panel=='new' else 80)
            assert all((u['q'],u['rep'],u['f'])==(q,r,f) and not u['trigger'] and all(not z['m']for z in u['rows'])
                   for u,(f,q,x,r)in zip(result,jobs,strict=True))
            save(path,result)
            log('checked',tag,panel,len(result))

if __name__=='__main__':
    e=Actor()
    try:
        option=read('job.json')
        if option=='check':evaluate(e)
        else:learn_batch(e,option)
    finally:e.sim.close()

