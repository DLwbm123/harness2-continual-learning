"""Sealed on-policy decoding on the two already designated development groups."""
from pathlib import Path
import sys, time, json
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE))
from channel import Actor, torch
import rollout, memory


def main():
    ts = time.time()
    cfg = json.loads((HERE/'cfg.json').read_text())
    trained = HERE.parent / f"trial{cfg['source']}"
    assert cfg['evaluate'] and not cfg['pilot']
    assert (trained/'exit1').read_text().strip()=='0'
    training = json.loads((trained/'complete.json').read_text())
    assert training['unchanged_zero'] and not training['cfg']['pilot']
    db = json.loads((HERE/'inputs.json').read_text())
    flow = json.loads((HERE/'order.json').read_text())
    assert list(map(len,flow))==[16,16] and len(db)==32
    assert all('ground_truth' not in v and 'id' not in v for v in db.values())
    assert not (set(db) & set(json.loads((trained/'inputs.json').read_text())))
    keys = [k for pair in zip(*flow,strict=True) for k in pair]
    models = torch.load(trained/'students.pt',weights_only=True,map_location='cpu')
    assert list(models) == training['keys']
    m = Actor()
    try:
        summary = {}
        for key in ['direct',*models,'RC']:
            prev = dict(m.stats)
            bank = None
            if key=='RC':
                sources = json.loads((HERE/'banks.json').read_text())
                assert len(sources[0])==len(sources[1])==40
                bank = memory.Bank(m,sorted(sources[0]+sources[1]))
            hook = m.install(models.get(key))
            try:
                runs = rollout.run(m,db,keys,lookup=bank,label=key)
                rollout.dump(HERE,key,runs)
                assert all(sum(bool(s) for s in row.retrieval)==(len(row.records) if bank else 0) for row in runs)
                calls = {a:v-prev.get(a,0) for a,v in m.stats.items()}
                if key in models:
                    assert m.patches['untouched_first']==calls['generated']
                    assert m.patches['patched_positions']==calls['output']-calls['generated']
                else:
                    assert not m.patches
                summary[key] = dict(n=len(runs),elapsed=time.time()-ts,
                                    calls=calls,patches=dict(m.patches))
                (HERE/'progress.json').write_text(json.dumps(summary))
                print('completed',key,len(summary),round(time.time()-ts,1),flush=True)
            finally:
                if hook is not None:
                    hook.remove()
        print('sealed',list(summary),flush=True)
        (HERE/'complete.json').write_text(json.dumps(dict(cfg=cfg,keys=summary,
            stats=dict(m.stats),elapsed=time.time()-ts)))
    finally:
        m.finish()


if __name__=='__main__':
    main()
