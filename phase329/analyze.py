"""Paired assessment of weak signals, without game outcomes."""
from collections import Counter
from pathlib import Path
from options import target
import json,sys
def read(p):return json.loads(Path(p).read_text())
def event(ep):
    obj=target(ep['goal'])
    key='take '+obj+' '
    seen=selected=okay=False
    bonus=Counter()
    for i,z in enumerate(ep['steps']):
        if any(action.startswith(key) for action in z['menu']):seen=True
        advice=z.get('recommend','')
        if advice:
            assert not seen and advice in z['menu']
            bonus['suggestions']+=1
            bonus['followed']+=int(z['valid'] and z['act']==advice)
        if z['valid'] and z['act'].startswith(key):
            selected=True
            part=z['act'].split()
            if z['obs'].lower().startswith('you pick up the '+' '.join(part[1:3])+' from '):okay=True
    assert not okay or selected and seen
    return dict(seen=int(seen),selected=int(selected),verified=int(okay),reward=ep['reward'],
                suggestions=bonus['suggestions'],followed=bonus['followed'],tokens=ep['tokens'],tries=ep['tries'],
                fallback=ep['fallback'],n=ep['n'])
def collect():
    split=read('split.json')['train']
    profiles={}
    records=[]
    for f in range(1,4):
        rows={k:read(f'output/{k}{f}.json') if k!='N' else read(f'../trial328/output/x{f}.json') for k in 'NUH'}
        assert all(len(eps)==16 for eps in rows.values())
        for q in range(4):
            room=int(split[f][q].split('/')[0].split('-')[-1])
            rid=profiles.setdefault(room,len(profiles))
            for r in range(4):
                eps={k:v[4*q+r] for k,v in rows.items()}
                assert all((e['q'],e['rep'],e['f'])==(q,r,f) for e in eps.values())
                assert len({e['goal'] for e in eps.values()})==1
                assert len({tuple(e['steps'][0]['menu']) for e in eps.values()})==1
                records.append(dict(f=f,q=q,r=r,layout=rid,arms={k:event(v) for k,v in eps.items()}))
    return records
def totals(rows):
    s={}
    for k in 'NUH':
        vals=[x['arms'][k] for x in rows]
        d={name:sum(x[name] for x in vals) for name in vals[0]}
        d.update(trials=len(rows),nonflat=sum(len({r['reward'] for r in vals[i:i+4]})>1 for i in range(0,len(vals),4)))
        s[k]=d
    return s
def compare(rows):
    assert len(rows)==48
    scores=totals(rows)
    by_stage=[totals([x for x in rows if x['f']==f]) for f in range(1,4)]
    by_layout=[totals([x for x in rows if x['layout']==k]) for k in sorted({x['layout'] for x in rows})]
    wins=sum(x['H']['verified']>x['U']['verified'] for x in by_stage)
    layouts=sum(x['H']['verified']>x['U']['verified'] for x in by_layout)
    h=scores['H']['verified']
    qualified=bool(wins>=2 and h-scores['U']['verified']>=4 and h-scores['N']['verified']>=4 and layouts>=2)
    pairs={}
    for i,j in ('HU','HN','UN'):
        a=[row['arms'][i]['verified']-row['arms'][j]['verified'] for row in rows]
        d=[sum(a[k:k+4]) for k in range(0,len(a),4)]
        pairs[i+j]=dict(gains=a.count(1),losses=a.count(-1),by_question=d,positives=sum(x>0 for x in d),negatives=sum(x<0 for x in d))
    return dict(total=scores,by_stage=by_stage,by_layout=by_layout,pairs=pairs,stage_wins=wins,layout_wins=layouts,advance=qualified)
if __name__=='__main__':
    records=collect() if len(sys.argv)==1 else read(sys.argv[1])
    result=compare(records)
    if len(sys.argv)==1:
        Path('output/anonymous.json').write_text(json.dumps(records))
        Path('output/report.json').write_text(json.dumps(result))
    print(json.dumps(result['total']),result['advance'])
