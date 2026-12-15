"""Blind predictions from sealed training states. No answer fields, scoring or updates."""
import torch,json,gzip,time
from pathlib import Path
import encode,fit
work=Path(__file__).parent.resolve()

@torch.no_grad()
def main():
    start=time.time()
    cfg=json.loads((work/'setup.json').read_text())
    source=work.parent/f"trial{cfg['fitted']}"
    assert (source/'exit1').read_text().strip()=='0'
    record=json.loads((source/'complete.json').read_text())
    assert all(q['argmax']==0 for q in record['validation'].values())
    assert cfg['splits']==['test'] and cfg['seeds']==record['cfg']['seeds']
    table=work/'table'
    stats=encode.extract(['test'],table)
    torch.cuda.empty_cache()
    head=fit.Head(table/'head.pt')
    test=[fit.Data(table/f'test{i}.pt',False) for i in range(10)]
    total=0
    with gzip.open(work/'blind.jsonl.gz','wt',compresslevel=4) as f:
        for seed in cfg['seeds']:
            for t in range(11):
                states=torch.load(source/f'w{seed}_{t}.pt',map_location='cuda',weights_only=True)
                assert list(states)==list(fit.ARMS)
                for arm,ab in states.items():
                    predictions=[]
                    for d in test:
                        v=d.read(head,ab)
                        assert torch.isfinite(v).all()
                        p=v.argmax(-1)
                        code=(p*(2**torch.arange(d.j,device='cuda'))).sum(-1)
                        predictions.append(code.tolist())
                    f.write(json.dumps([seed,t,arm,predictions],separators=(',',':'))+'\n')
                    total+=1
            print('done',seed,total,flush=True)
    assert total==len(cfg['seeds'])*11*len(fit.ARMS)
    (work/'complete.json').write_text(json.dumps(dict(cfg=cfg,count=total,stats=stats,elapsed=time.time()-start)))
if __name__=='__main__':main()
