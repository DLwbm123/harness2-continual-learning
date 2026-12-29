"""Produce only aggregate/public numeric evidence, never trajectories, text or paths."""
from pathlib import Path
import json,sys
from statistics import mean
from io328 import OUT,out,read,weights

def collect():
    assert Path('guard.exit').read_text().strip()=='0' and Path('evaluated').exists()
    assert read('sealed')['paths']==read(out('paths'))
    stats={p.name[5:]:read(p/'stats.json') for p in OUT.glob('entry*') if (p/'stats.json').exists()}
    assert all('mode' in row for row in stats.values())
    decision=read(out('decision'))
    for card in [decision['old'],*decision['rules']]:
        if card is not None:
            for key in list(card):
                if key not in ('support','contrary','unknown','net'):del card[key]
    data={}
    for k in ['x0','x1','x2','x3','y2','y3','g1','g2','g3','f1','f2','f3','retry0','retry1','retry2',*sorted(set(decision['dedup'].values()))]:
        if not out(k).is_file():continue
        eps=read(out(k))
        data[k]=dict(n=len(eps),mean_progress=mean(r['reward'] for r in eps),
            **{q:sum(r[q] for r in eps) for q in ('tokens','fallback','tries','unaligned','trigger')},
            steps=sum(r['n'] for r in eps))
    ev=read(out('eval'))
    if out('eval_control').exists():
        ev['control']=read(out('eval_control'))
    costs={k:dict(n=len(v),steps=sum(len(r['acts']) for r in v),
                  **{q:sum(r[q] for r in v) for q in ('tokens','fallback','tries')}) for k,v in ev.items()}
    history=[json.loads(x) for x in Path('resources.jsonl').read_text().splitlines() if x.strip()]
    start=int(Path('start').read_text())
    elapsed=history[-1]['at']-start
    peak=max(row.get('bytes',0) for row in history)
    assert elapsed<86400 and peak<50_000_000_000
    r=dict(elapsed_s=elapsed,policy_freeze_s=read('sealed')['at']-start,
           evaluation_freeze_s=read('evaluated')['at']-start,peak_mib=max(row.get('mib',0) for row in history),
           storage_bytes=peak,guard_exits=[row['guard_exit'] for row in history if 'guard_exit' in row])
    book=[sum(bool(v) for v in read(out('notes'+str(i)))) for i in range(3)]
    return dict(paths=read(out('paths')),score=read(out('score')),decisions=decision,
                updates=stats,training=data,cards=book,evaluation=costs,resources=r)
if __name__=='__main__':print(json.dumps(collect(),allow_nan=False))
