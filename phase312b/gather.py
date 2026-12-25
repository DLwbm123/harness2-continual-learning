"""Confirm completion, aggregate per-cell stage/step diagnostics, export no source text."""
from pathlib import Path
import math
import json
import os
os.environ.setdefault('SLOT','5')
from measure import KEYS,OUTPUT

TAGS=['success','no_pickup_option','missed_pickup','no_transform_option','missed_transform',
      'no_first_delivery','no_second_pickup','no_finish_option','missed_finish','full_without_success']

def read(path):return json.loads(path.read_text())

def gather_cell(name):
    is_text=name[-1]=='G'
    size=8 if is_text else 16
    need=[f'{f}/{key}/{i}' for key,n in [('probe',6),('held',14)] if key=='held' or not is_text
          for i in range(n) for f in range(6)]
    data={}
    seconds=0.
    for base in range(0,len(need),size):
        batch=read(OUTPUT/f'{name}.{base:03}.json')
        assert batch['name']==name and batch['seconds']>0
        assert [x['id'] for x in batch['rows']]==need[base:base+size]
        seconds+=batch['seconds']
        for row in batch['rows']:
            a=dict(zip(KEYS,row['metrics'],strict=True))
            assert all(math.isfinite(x) and x>=0 for x in a.values())
            assert 1<=a['steps']<=50 and a['win'] in (0,1)
            assert 0<=a['rule1000']<=1000 and a['inputs']>=a['steps']
            assert row['phase'] in TAGS and (row['phase']=='success')==bool(a['win'])
            if is_text:
                assert a['steps']<=a['tries']<=a['steps']*5
                assert a['max_input']+3072<=20480 and a['outputs']<=a['tries']*3072
                assert a['fallback']*5<=a['tries'] and a['prefix_fixed']<=a['steps']
            else:
                assert a['label_perturbed']<=a['label_checks']<=6
                assert a['outputs']==a['steps'] and not a['tries']
                assert a['max_input']<=2048 and a['menu_mass']<=a['steps']+.002
                assert a['unforced_top']<=a['free_valid']<=a['steps']
            data[row['id']]=(TAGS.index(row['phase']),a)
    assert set(data)==set(need)
    blocks=[[data[f'{f}/held/{i}'] for i in range(14)] for f in range(6)]
    outcomes=[''.join(str(q) for q,_ in block) for block in blocks]
    early=[] if is_text else [''.join(str(data[f'{f}/probe/{i}'][1]['win']) for i in range(6)) for f in range(6)]
    def reduce(items):
        return [round((max if k=='max_input' and items else sum)(a[k] for a in items),6) for k in KEYS]
    return dict(stage=outcomes,probe=early,totals=[reduce([a for q,a in block]) for block in blocks],
                any_fallback=[''.join(str(int(a['fallback']>0)) for _,a in block) for block in blocks],
                any_prefix_fix=[''.join(str(int(a['prefix_fixed']>0)) for _,a in block) for block in blocks],
                failed=reduce([a for block in blocks for q,a in block if q]),
                early_failure=sum(bool(q) and a['steps']<50 for block in blocks for q,a in block),
                success_below_full=sum(not q and a['rule1000']<1000 for block in blocks for q,a in block),
                seconds=round(seconds,3))

def export():
    assert Path('guard.exit').read_text().strip()=='0'
    start=int(Path('start').read_text())
    deadline=int(Path('deadline').read_text())
    guard=[json.loads(line) for line in Path('resources.jsonl').read_text().splitlines()]
    peak=max(t['bytes'] for t in guard)
    assert 0<peak<39000000000 and deadline-start==82800
    assert all(k==0 for k in guard[-1]['exit'].values()) and start<guard[-1]['at']<deadline
    cohort=read(Path('cohort.json'))
    assert len({p.split('/')[0] for d in cohort for k in ('fit','held','probe') for p in d[k]})==264
    info={}
    for card,role in zip('57','BD'):
        for token in [card+'.done',role+'0.ok',role+'1.ok']:
            assert start<float((OUTPUT/token).read_text())<deadline
        warm=read(OUTPUT/('warm'+role+'.json'))
        assert warm['joint'] and (warm['delta']<=.05 if role=='B' else warm['delta']>=1e-5)
        info[role]=warm
    return dict(families=[g['family'] for g in cohort],tags=TAGS,columns=KEYS,
                cells={a+b:gather_cell(a+b) for a in 'BD' for b in 'OHG'},warmup=info,
                elapsed_s=round(guard[-1]['at']-start,1),disk_peak_sampled=peak)

if __name__=='__main__':print(json.dumps(export(),separators=(',',':'),allow_nan=False))
