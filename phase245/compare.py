"""Blind evaluation in an independent process with immutable adapters and optional banks."""
from pathlib import Path
import sys,time,json
here=Path(__file__).resolve().parent
sys.path.insert(0,str(here))
from model import Device
import memory,rollout,factors,torch

def main():
    ts=time.time()
    db=json.loads((here/'inputs.json').read_text())
    flow=json.loads((here/'order.json').read_text())
    cfg=json.loads((here/'cfg.json').read_text())
    root=here.parent/f"trial{cfg['source']}"
    seal=json.loads((root/'complete.json').read_text())
    assert (root/'exit1').read_text().strip()=='0'
    assert seal['cfg']['dev']==cfg['dev']
    if cfg['dev']:
        flow=flow[2:]
        assert list(map(len,flow))==[8]*3
    else:assert list(map(len,flow))==[50,50,28]
    db={k:db[k] for row in flow for k in row}
    assert all('ground_truth' not in v and 'id' not in v for v in db.values())
    pair=[k for row in zip(*flow[:2],strict=True)for k in row]
    allkeys=pair+flow[2]
    packages=torch.load(root/'students.pt',weights_only=True,map_location='cpu')
    assert list(packages)==seal['keys']
    m=Device()
    try:
        summary={}
        def test(name,keys,policy=None,bank=None):
            prev=dict(m.stats)
            paths=rollout.run(m,db,keys,policy=policy,lookup=bank,label=name)
            rollout.dump(here,name,paths)
            assert all(sum(bool(x) for x in a.retrieval)==(len(a.records) if bank else 0) for a in paths)
            summary[name]=dict(n=len(paths),elapsed=time.time()-ts,
                           calls={k:x-prev.get(k,0)for k,x in m.stats.items()})
            (here/'progress.json').write_text(json.dumps(summary))
        if cfg.get('param',True):
            test('direct',allkeys)
            test('O',allkeys,policy=rollout.direct)
            for key,pack in packages.items():
                policy=factors.Decision(m,pack)
                test(key,pair if key.endswith('_first') else allkeys,policy=policy)
            (here/'parameter.json').write_text(json.dumps(summary))
        if cfg.get('banks',True):
            notes=[json.loads((root/f'notes{i}.json').read_text())for i in range(2)]
            for label,field in [('RB','notes'),('RC','refined')]:
                if field not in notes[0]:continue
                for j in range(2):
                    test(str(j)+'_'+label+'_first',pair,bank=memory.Bank(m,notes[j][field]))
                # Retrieval over a set is invariant to the acquisition order.
                test(label,allkeys,bank=memory.Bank(m,sorted(notes[0][field]+notes[1][field])))
        print('sealed',list(summary),flush=True)
        (here/'complete.json').write_text(json.dumps(dict(cfg=cfg,keys=summary,stats=dict(m.stats),
                                elapsed=time.time()-ts)))
    finally:m.finish()
if __name__=='__main__':main()
