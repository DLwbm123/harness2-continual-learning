"""Training worker and numerical input checks. This directory never receives the evaluation split."""
from pathlib import Path
import os,sys,time,json
here=Path(__file__).resolve().parent
sys.path.insert(0,str(here))
from model import Device
import memory,teach,factors,rollout,torch
def write(name,value):
    p=here/(name+'.json')
    temp=p.with_suffix('.part')
    temp.write_text(json.dumps(value,allow_nan=False));temp.replace(p)

def main():
    ts=time.time()
    db=json.loads((here/'inputs.json').read_text())
    flow=json.loads((here/'order.json').read_text())
    cfg=json.loads((here/'cfg.json').read_text())
    if cfg['dev']:
        groups=[flow[0][::2],flow[1][1::2]]
        assert list(map(len,groups))==[4,4]
        db={k:db[k]for row in groups for k in row}
    else:
        assert list(map(len,flow))==[50,50]
        groups=flow
    assert len(db)==len(set(sum(groups,[])))==sum(map(len,groups))
    assert all('ground_truth' not in v and 'id' not in v for v in db.values())
    m=Device()
    try:
        bundles=[]
        for ix,g in enumerate(groups):
            items=memory.collect(m,db,[g],refine=cfg['refine'])[0]
            bundles.append(items)
            write('bundle'+str(ix),items)
            write('notes'+str(ix),{k:items[k]for k in ('notes','refined')if k in items})
            print('task',ix,'elapsed',round(time.time()-ts,2),flush=True)
        packages={};summaries={};checks={}
        for j in range(2):
            name=str(j)
            current=bundles[j]
            other=bundles[1-j]
            models,rep=teach.transfer(m,current,other,350)
            summaries[name]=rep
            print('trained',j,rep,flush=True)
            write('fit',summaries)
            for key,pack in models.items():packages[name+'_'+key]=pack
            sample=list(dict.fromkeys(current['X']+other['X']))
            n=min(8,len(sample))
            prompts=[sample[i*len(sample)//n] for i in range(n)]
            checks[name]=teach.verify(m,models,prompts)
            write('validation',checks)
        torch.save(packages,here/'students.pt')
        torch.save(m.gates,here/'probes.pt')
        assert all(x['same_sign']==0 and x['same_error']<.0005 and x['sign']==0 and x['max_error']<.0005 for row in checks.values() for x in row.values())
        print('sealed',list(packages),flush=True)
        write('complete',dict(fit=summaries,checks=checks,keys=list(packages),cfg=cfg,stats=dict(m.stats),
                              elapsed=time.time()-ts))
    finally:m.finish()
if __name__=='__main__':main()
