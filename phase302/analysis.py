"""Order-paired point estimates. Reuse identical test identities across checkpoints."""
import json
from pathlib import Path
from statistics import mean

def item_amr(cell):
    return mean(c/t for c,t in zip(cell['correct'],cell['applicable'],strict=True))

def delta(a,b):
    assert a['applicable']==b['applicable']
    w=[v-u for v,u in zip(a['correct'],b['correct'])]
    return dict(amr=item_amr(a)-item_amr(b),fsr=a['fsr']-b['fsr'],
                pooled=sum(w)/sum(b['applicable']),net=sum(w),better=sum(x>0 for x in w),
                tied=w.count(0),worse=sum(x<0 for x in w),
                acquired=sum(x>y for x,y in zip(a['full'],b['full'])),
                lost=sum(x<y for x,y in zip(a['full'],b['full'])))

def compare(cells,previous=None):
    arms=['base','memory','joint']
    seeds=[11,23,37]
    rows={(r['seed'],r['arm'],r['checkpoint']):r for r in cells}
    assert len(rows)==len(cells)==45
    for r in cells:
        assert len(r['full'])==14 and r['applicable']==cells[0]['applicable']
        assert sum(r['applicable'])==1518 and abs(r['amr']-item_amr(r))<1e-8
        assert abs(r['fsr']-mean(r['full']))<1e-8
    audit=[]
    curve=[]
    for s in seeds:
        b=rows[s,'base',0]
        audit.append(dict(seed=s,initial_match=all(rows[s,k,0]['correct']==b['correct'] for k in arms),
              stable_base=all(rows[s,'base',p]['correct']==b['correct'] for p in range(0,101,25)),
              initial_vs_first=delta(b,rows[seeds[0],'base',0])))
    for p in range(0,101,25):
        row={'checkpoint':p}
        for arm in arms:
            r=[rows[s,arm,p] for s in seeds]
            row[arm]={k:mean(q[k] for q in r) for k in ('fsr','amr','pooled')}
        for a,b in [('joint','memory'),('memory','base'),('joint','base')]:
            dd=[delta(rows[s,a,p],rows[s,b,p]) for s in seeds]
            row[a+'_minus_'+b]=dict(by_order=dd,average={k:mean(z[k] for z in dd)
                                                     for k in ['fsr','amr','pooled']})
        curve.append(row)
    out=dict(seeds=seeds,unique_tests=14,audit=audit,curve=curve)
    if previous is not None:
        old=next(r for r in previous if r['arm']=='base' and r['checkpoint']==0)
        out.update(previous_base=dict(amr=item_amr(old),pooled=old['amr'],fsr=old['fsr']),
                   versus_previous=[delta(rows[s,'base',0],old) for s in seeds])
    return out

if __name__=='__main__':
    root=Path(__file__).resolve().parent
    old=root.parent/'phase301'/'recorded'/'summary.json'
    new=root/'recorded'/'summary.json'
    print(json.dumps(compare(json.loads(new.read_text())['cells'],
              json.loads(old.read_text())['cells']),indent=2))
