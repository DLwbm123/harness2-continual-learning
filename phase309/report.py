"""Read completed aggregate-only outputs. No contact with sampling, selection or GPUs."""
import sys,json,statistics
from pathlib import Path
from collections import Counter
root=Path(sys.argv[1] if len(sys.argv)>1 else 'output')
def load(name,ids):
    p=root/(name+'.json')
    if not p.is_file():
        return None
    x=json.loads(p.read_text())
    assert x['key']==name and x['n']==len(x['rows'])==len(ids)
    scores={row['id']:row['win'] for row in x['rows']}
    assert set(scores)==set(ids) and set(scores.values())<={0,1}
    assert sum(scores.values())==x['win']
    return scores
def split(rows,kind):
    return {k:v for k,v in rows.items() if k.split('/')[1]==kind}
def paired(cur,old):
    assert set(cur)==set(old)
    diff=[v-old[k] for k,v in cur.items()]
    by=[sum(cur[k]-old[k] for k in cur if k.startswith(str(f)+'/')) for f in range(6)]
    return dict(delta_pp=round(100*sum(diff)/len(diff),3),
                recovered=diff.count(1),lost=diff.count(-1),net_by_family=by)
def rates(x):
    return dict(wins=sum(x.values()),n=len(x),pct=round(100*sum(x.values())/len(x),2))
def analyze():
    ids=[f"{f}/probe/{j}" if j<6 else f"{f}/held/{j-6}" for j in range(20) for f in range(6)]
    start=[load('base5',ids[:60]),load('base7',ids[60:])]
    result={'development_only':True,'endpoints':{},'runs':{},'transfer_comparisons':{}}
    scores={}
    if all(start):
        scores['frozen']={**start[0],**start[1]}
    for a in 'ASRH':
        lp=root/(a+'.jsonl')
        if not lp.is_file():continue
        items=[json.loads(z) for z in lp.read_text().splitlines() if z.endswith('}')]
        if not items:continue
        # Count retries in real consumption. Keep last batch for the final trace.
        last={(r['stage'],r['batch']):r for r in items}
        hist=list(last.values())
        result['runs'][a]=dict(batches=len(hist),attempts=len(items),steps=sum(r['active']>0 for r in hist),
            groups=sum(r['active'] for r in hist),peak_bytes=max(r['allocated'] for r in items),
            max_logp_error=max(r['max_error'] for r in items),
            actions=sum(r['decisions'] for r in hist),perturbed=sum(r['offsets'] for r in hist),
            changed_choice=sum(r['argmax_flips'] for r in hist),seen_tokens=items[-1]['tokens'])
        if (root/(a+'.done')).is_file():
            assert set(last)=={(k,b) for k in range(12) for b in range(3)}
            scores[a]=load(a+'.final',ids)
            assert scores[a] is not None
    for a,sc in scores.items():
        ep=result['endpoints'][a]=dict(all120=rates(sc),transfer84=rates(split(sc,'held')),
                                      retention36=rates(split(sc,'probe')))
        if a=='frozen':continue
        blocks=[]
        for stage in range(12):
            row=load(f'{a}.block{stage:02}',[f'{stage%6}/probe/{i}' for i in range(6)])
            assert row is not None
            blocks.append(row)
        for j,key in [(0,'first_acquisition'),(6,'second_acquisition')]:
            tmp={k:v for bs in blocks[j:j+6] for k,v in bs.items()}
            ep[key]={**rates(tmp),'bwt':paired(split(sc,'probe'),tmp)}
        for b in (['frozen']+(['A','R','H'] if a=='S' else [])):
            if b not in scores:continue
            result['transfer_comparisons'][a+'-'+b]=paired(split(sc,'held'),split(scores[b],'held'))
    return result
if __name__=='__main__':print(json.dumps(analyze(),indent=2))
