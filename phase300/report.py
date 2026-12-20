"""Recompute all comparison cells and the paired terminal contrasts."""
import json
from pathlib import Path

def summarize(table):
    result = {}
    rows=table['cells']
    assert len(rows)==15
    for row in rows:
        key=row['checkpoint'],row['arm']
        assert key not in result
        pairs=list(zip(row['correct'],row['applicable'],row['full'],strict=True))
        assert len(pairs)==14 and all(0<=c<=t and t>0 and (c==t)==bool(win) for c,t,win in pairs)
        assert abs(sum(row['full'])/14-row['fsr'])<1e-8
        assert abs(sum(row['correct'])/sum(row['applicable'])-row['amr'])<1e-8
        result[key]=row
    print('learned   method    FSR    AMR   changed decisions   repeated tools')
    for pct in (0,25,50,75,100):
        for arm in ['base','memory','joint']:
            r=result[pct,arm]
            if not pct or arm=='base':
                assert r['correct']==result[0,'base']['correct']
            print(f"{pct:3d}%    {arm:7s}  {sum(r['full']):2d}/14   {100*r['amr']:5.2f}%    {r['flips']:3d}     {r['repeats']:2d}")
    for alt in ['memory','base']:
        x,y=result[100,'joint'],result[100,alt]
        assert x['applicable']==y['applicable']
        print('joint vs',alt)
        for k in ('full','correct'):
            pairs=list(zip(x[k],y[k]))
            print(k,'gain',sum(a>b for a,b in pairs),'loss',sum(a<b for a,b in pairs),'net',sum(a-b for a,b in pairs))
    rows=table['heads']
    assert [v['n'] for v in rows]==[7,14,21,28]
    print('screened and retained',[(len(v['directions']),sum(s['used'] for s in v['directions'])) for v in rows])
    print(table['resources'])
    return result

if __name__=='__main__':
    summarize(json.loads((Path(__file__).resolve().parent/'recorded'/'summary.json').read_text()))
