"""Replicate identity and order comparisons on the new cohort with a separate prior-dev table."""
import json,sys
from pathlib import Path
base=Path(__file__).resolve().parent
sys.path.insert(0,str(base.parent/'phase311'))
from analyze_events import analyze,rates,check,contrast
def compute(raw):
    out=analyze(raw,pairs=(('D','A'),('E','C'),('E','D'),('C','A')))
    scores=raw['fresh']
    out['fresh_rates']={a:rates(check(v,24)) for a,v in scores.items()}
    paired={}
    for a,b in [(k,'base') for k in scores if k!='base']+[
            ('priorD','priorA'),('priorM','priorD'),('priorM','priorP'),('priorP','priorD'),
            ('D','A'),('E','C'),('D','priorD'),('A','priorA'),('E','D'),('C','A')]:
        diff=contrast(scores[a],scores[b])
        net=diff['net_family']
        diff['excl_family_pp']=[round(100*(sum(net)-x)/120,2) for x in net]
        diff['moves_by_family']=[[sum(a1>b1 for a1,b1 in zip(x,y)),sum(a1<b1 for a1,b1 in zip(x,y))]
                                 for x,y in zip(scores[a],scores[b])]
        paired[a+'-'+b]=diff
    out['fresh_pairs']=paired
    out['fresh_audit_s']=raw['extra_audit_seconds']
    return out
if __name__=='__main__':
    print(json.dumps(compute(json.loads((base/'recorded/summary.json').read_text())),indent=2))
