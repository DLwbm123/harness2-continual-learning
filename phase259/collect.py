"""Learn from training/diagnostic prompts only. Test dialogs are not staged here."""
from pathlib import Path
import sys, time, json
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE))
from channel import Actor, torch
import solver, rollout


def main():
    start = time.time()
    cfg = json.loads((HERE/'cfg.json').read_text())
    n, keep = (4, 3) if cfg['pilot'] else (50, 40)
    flow = json.loads((HERE/'order.json').read_text())
    db = json.loads((HERE/'inputs.json').read_text())
    notes = json.loads((HERE/'banks.json').read_text())
    assert [len(v) for v in flow] == [n,n] and len(db)==2*n
    assert [len(v) for v in notes] == [keep,keep]
    assert all('ground_truth' not in v and 'id' not in v for v in db.values())
    m = Actor()
    try:
        banks = [solver.Index(m, group) for group in notes]
        data, audit = [], []
        test_prompts = []
        for j, codes in enumerate(flow):
            m.traces = []
            m.cache.clear()
            # The small interface pilot batched exploration. All full runs decode singly.
            m.singleton = not cfg['pilot']
            episodes = rollout.run(m, db, codes, label='acquire'+str(j))
            users = [x.records[0][2] for x in episodes]
            assert users[:keep] == banks[j].keys
            num = sum(len(x.records) for x in episodes)
            traces = m.traces
            m.traces = None
            assert len(traces)==num, (len(traces), num)
            test_prompts.extend([t[2] for t in traces[:2]])
            print('acquired',j,len(traces),round(time.time()-start,1),flush=True)
            if j==0:
                _, _, sample, ids = next(t for t in traces if len(t[3])>2)
                pos = [0,1,len(ids)-1]
                f,g = [m.read(sample,ids,pos) for _ in range(2)]
                print('probe stability',float((f-g).abs().max()),flush=True)
                assert torch.equal(f,g)
            block = solver.build(m, banks, j, users, keep, traces)
            data.append(block)
            desc = [solver.description(b) for b in block]
            assert desc[0]['semantic'] > 0
            audit.append(desc)
            print('data',j,desc,round(time.time()-start,1),flush=True)
        matrices, report = solver.solve(data)
        print('solved',list(matrices),round(time.time()-start,1),flush=True)
        m.singleton = True
        variants = [None,torch.zeros_like(matrices['P']),matrices['0_T']]
        responses = []
        checks = []
        for w in variants:
            hook = m.install(w)
            try:
                responses.append(m.generate(test_prompts, cap=48))
                counts = dict(m.patches)
                if w is not None:
                    assert counts['untouched_first'] == len(test_prompts)
                    assert counts['patched_positions']>0
                checks.append(counts)
            finally:
                if hook is not None:
                    hook.remove()
        assert responses[0]==responses[1]
        if not cfg['pilot']:
            torch.save(matrices,HERE/'students.pt')
        summary = dict(cfg=cfg,stats=dict(m.stats),input_stats=audit,probe=report,keys=list(matrices),
                       unchanged_zero=True,paths_changed=sum(a!=b for a,b in zip(responses[0], responses[2])),
                       integration=checks,elapsed=time.time()-start)
        (HERE/'complete.json').write_text(json.dumps(summary,allow_nan=False))
        print('sealed',cfg,summary['integration'],flush=True)
    finally:
        m.finish()
if __name__=='__main__':
    main()
