"""Read anonymous paired endpoints. Missing comparisons are never filled from another seed."""
from pathlib import Path
import json

OUT=Path('output')
STREAMS=(3128800,3129800)
SLOTS={'5':'U','7':'C'}

def load(p):return json.loads(p.read_text())

def audit(slot,stage,seed):
    name=f'{slot}.{stage}.{seed}'
    packets=[load(OUT/f'{name}.{base}.audit') for base in range(24,84,8)]
    assert [len(p['rows']) for p in packets]==[8]*7+[4]
    rows=[r for p in packets for r in p['rows']]
    assert [r['id'] for r in rows]==[f'{f}/held/{i}' for i in range(4,14) for f in range(6)]
    assert all(r['win'] in (0,1) and r['offer'] in (0,1) and 0<=r['fallback']<=r['steps']<=50
               and r['steps']>0 and r['outputs']>=r['steps'] for r in rows)
    warm=load(OUT/f'warm{name}.json')
    assert warm['delta']>=1.e-5 and warm['joint']>0
    usage=load(OUT/f'{name}.score.ok')
    return dict(wins=[r['win'] for r in rows],fallback=[r['fallback'] for r in rows],
                offered=[r['offer'] for r in rows],steps=sum(r['steps'] for r in rows),
                tokens=sum(r['outputs'] for r in rows),seconds=sum(p['seconds'] for p in packets),
                warm_delta=warm['delta'],usage=usage)

def complete(stage):
    return all((OUT/f'{s}.{stage}.{seed}.score.ok').exists() for s in SLOTS for seed in STREAMS)

def gather(state='finished'):
    assert state in ('finished','terminals','interrupted')
    start=int(Path('start').read_text())
    cutoff=int(Path('deadline').read_text())
    events=[json.loads(line) for line in Path('resources.jsonl').read_text().splitlines()]
    peak=max(x['bytes'] for x in events)
    assert cutoff-start==82800
    assert all((OUT/f'entry{s}.{j}').is_symlink() for s in SLOTS for j in (2,6))
    assert not Path('update.py').exists()
    if state=='finished':
        assert int(Path('guard.exit').read_text())==0 and all(v==0 for v in events[-1]['exit'].values())
        assert start<events[-1]['at']<cutoff and 0<peak<39_000_000_000
        assert all(start<load(OUT/(s+'.done'))['at']<cutoff for s in SLOTS)
        assert complete(2) and complete(6)
    if state=='interrupted':assert (Path('guard.exit')).is_file()
    assert complete(6)
    stages=[6] if state=='terminals' or not complete(2) else [2,6]
    arms={k:{f'{j}.{s}':audit(slot,j,s) for j in stages for s in STREAMS}
          for slot,k in SLOTS.items()}
    return dict(state=state,stages=stages,arms=arms,elapsed_s=round(events[-1]['at']-start,1),
                disk_peak_sampled=peak)

if __name__=='__main__':print(json.dumps(gather(),separators=(',',':'),allow_nan=False))
