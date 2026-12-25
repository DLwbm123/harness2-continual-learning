"""All or nothing collection. Requires 311's collect.py on the Python path."""
from pathlib import Path
import sys,json
sys.path.insert(0,str(Path(__file__).resolve().parent.parent/'phase311'))
from collect import export,encode

def group(d):
    assert len(d)==144
    return [''.join(d[f'{f}/extra/{i}'] for i in range(24)) for f in range(6)]

def collect():
    result=export(('DC','AE'),terminal=('A','C'))
    raw=json.loads(Path('cohort.json').read_text())
    reserve=json.loads(Path('reserve.json').read_text())
    first={p.split('/')[0] for d in raw for k in ('fit','probe','held') for p in d[k]}
    new={p.split('/')[0] for fam in reserve for p in fam}
    assert len(reserve)==6 and all(len(f)==24 for f in reserve)
    assert len(first)==264 and len(new)==144 and not first&new
    assert all(p.split('-')[0]==raw[i]['family'] for i,g in enumerate(reserve) for p in g)
    keys=[f'{f}/extra/{i}' for i in range(24) for f in range(6)]
    scores={'base':group({**encode('extra.base5',keys[:80]),**encode('extra.base7',keys[80:])})}
    costs={name:round(json.loads(p.read_text())['seconds'],1) for p in sorted(Path('output').glob('extra.*.json'))
           for name in [p.stem.split('.')[1]]}
    assert set(costs)=={'base5','base7','priorA','priorP','priorM','priorD','newD','newA','newC','newE'}
    for arm in 'ADMP':
        scores['prior'+arm]=group(encode('extra.prior'+arm,keys))
    for a,arm in result['arms'].items():
        arm['order']=list(range(6)) if a in 'AD' else list(reversed(range(6)))
        log=Path('output')/(a+'.jsonl')
        for line in log.read_text().splitlines():
            b=json.loads(line)
            assert b['family']==arm['order'][b['stage']%6]
            assert b['offsets']==b['argmax_flips']==0
        scores[a]=group(encode('extra.new'+a,keys))
    result['fresh']=scores
    result['extra_audit_seconds']=costs
    return result
if __name__=='__main__': print(json.dumps(collect(),separators=(',',':'),allow_nan=False))
