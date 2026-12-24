"""Recompute paired development effects with only Python's standard library."""
from collections import Counter
from itertools import combinations_with_replacement
from math import factorial,prod,ceil
from pathlib import Path
import json,sys

def check(rows,width):
    assert len(rows)==6 and all(len(row)==width and set(row)<={'0','1'} for row in rows)
    return rows

def rates(rows):
    wins=[row.count('1') for row in rows]
    n=sum(map(len,rows))
    return dict(wins=sum(wins),n=n,pct=round(100*sum(wins)/n,2),family=wins)

def family_interval(diff,n):
    # Enumerate all 6^6 ordered resamples of task families by their multiplicities.
    dist=Counter()
    for idx in combinations_with_replacement(range(6),6):
        w=factorial(6)//prod(factorial(v) for v in Counter(idx).values())
        dist[sum(diff[i] for i in idx)]+=w
    assert sum(dist.values())==6**6
    def q(p):
        total=0
        for number,count in sorted(dist.items()):
            total+=count
            if total>=ceil(p*6**6):return round(100*number/n,2)
    return [q(.025),q(.975)]

def contrast(new,ref):
    assert len(new)==len(ref)==6 and len(set(map(len,new+ref)))==1
    pairs=Counter(zip(''.join(ref),''.join(new)))
    gained=pairs['0','1']
    lost=pairs['1','0']
    n=sum(pairs.values())
    net=[x.count('1')-y.count('1') for x,y in zip(new,ref)]
    assert sum(net)==gained-lost
    return dict(gained=gained,lost=lost,both=pairs['1','1'],neither=pairs['0','0'],
                pp=round(100*(gained-lost)/n,2),net_family=net,
                family_bootstrap_95_pp=family_interval(net,n))

def cost(run,cols):
    z=[dict(zip(cols,d,strict=True)) for d in run['train']]
    assert len(z)==36
    byfamily={}
    for f in range(6):
        row=[a for i,a in enumerate(z) if (i//3)%6==f]
        byfamily[str(f)]={k:sum(x[k] for x in row) for k in ('active','positive','full','decisions','offsets','flips')}
    c={k:sum(x[k] for x in z) for k in ('active','positive','full','decisions','offsets','flips')}
    c.update(steps=sum(a['active']>0 for a in z),nonzero_grad=sum(a['grad_norm']>0 for a in z),
             logp_error_max=max(a['logp_error'] for a in z),memory_peak_bytes=max(a['peak_bytes'] for a in z),
             tokens_to_last_training_batch=z[-1]['tokens'],wall_s_no_retries=round(sum(run['stage_s'])+run['final_audit_s'],1),
             recorded_attempts=run['recorded_attempts'],decisions_with_retries=run['decisions_including_retries'],
             families=byfamily)
    return c

def analyze(raw):
    before=raw['before']
    arms=raw['arms']
    check(before['transfer'],14)
    check(before['retention'],6)
    out=dict(before={k:rates(x) for k,x in before.items()},arms={},transfer_pairs={},retention_pairs={})
    for key,x in arms.items():
        new=check(x['transfer'],14)
        last=check(x['retention'],6)
        first=check(x['after_stage'][:6],6)
        revisit=check(x['after_stage'][6:],6)
        out['arms'][key]=dict(transfer=rates(new),retention=rates(last),
            total_wins=rates(new)['wins']+rates(last)['wins'],first=rates(first),second=rates(revisit),
            first_vs_initial=contrast(first,before['retention']),
            final_vs_first=contrast(last,first),final_vs_second=contrast(last,revisit),
            last_family_rebatch_changes=sum(i!=j for i,j in zip(last[-1],revisit[-1])),
            cost=cost(x,raw['columns']))
    for a,b in [(k,'before') for k in arms]+[('S','A'),('S','R'),('S','H'),('H','A'),('R','A')]:
        ref=before if b=='before' else arms[b]
        for metric in ('transfer','retention'):
            out[metric+'_pairs'][a+'-'+b]=contrast(arms[a][metric],ref[metric])
    return out

if __name__=='__main__':
    src=Path(sys.argv[1]) if len(sys.argv)>1 else Path(__file__).parent/'recorded'/'summary.json'
    print(json.dumps(analyze(json.loads(src.read_text())),indent=2))
