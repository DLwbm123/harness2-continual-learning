"""Exact, descriptive parent sign-flips and paired win/loss counts."""
import json,itertools
from pathlib import Path

def paired(arms,k,protocol):
    gains=[0]*9
    seeds=[0]*3
    win=loss=0
    for a,b in zip(arms['J']['rows'],arms[k]['rows'],strict=True):
        assert (a['q'],a['rep'])==(b['q'],b['rep'])
        d=a[protocol]['same']-b[protocol]['same']
        win+=d>0
        loss+=d<0
        gains[a['q']]+=d
        seeds[a['rep']]+=d
    p=sum(abs(sum(t*x for t,x in zip(s,gains)))>=abs(sum(gains))
             for s in itertools.product([-1,1],repeat=len(gains)))/2**len(gains)
    return dict(win=win,loss=loss,net=win-loss,seeds=seeds,parent_delta=gains,p=p,
                parent_net=sum((x>0)-(x<0) for x in gains))

def analyze(arms):
    counts={}
    pairs={}
    for k,arm in arms.items():
        rows=arm['rows']
        assert [(x['q'],x['rep']) for x in rows]==[(q,r) for q in range(9) for r in range(3)]
        counts[k]=dict(affected=sum(x['repairs']>0 for x in rows),calls=sum(x['repairs'] for x in rows))
        for v in ('original','fixed'):
            counts[k][v]={f:sum(x[v][f] for x in rows) for f in rows[0][v]}
        if k!='J':
            o=paired(arms,k,'original')
            a=paired(arms,k,'fixed')
            gate=a['net']>=3 and a['parent_net']>=2 and sum(x>0 for x in a['seeds'])>=2 and o['net']>=0
            pairs[k]=dict(original=o,fixed=a,passed=gate)
    return dict(counts=counts,pairs=pairs,advance=all(pairs[k]['passed'] for k in 'TH'))

if __name__=='__main__':
    r=json.loads(Path('recorded/summary.json').read_text())
    assert analyze(r['arms'])==r['summary']
    print(r['summary'])
