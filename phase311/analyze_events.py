"""Aggregate paired changes, genuine within-cycle loss and time-local credit diagnostics."""
import json,sys,statistics
from pathlib import Path
base=Path(__file__).resolve().parent
sys.path.insert(0,str(base.parent/'phase309'))
from analyze import rates,check,contrast

def stats(rows):
    on=[r for r in rows if r['active']]
    after=[r for r in rows if r['bank_size']>0]
    totals={k:sum(r[k] for r in rows) for k in
        ('active','final_active','positive','full','placements','decisions','offsets','argmax_flips',
         'optimistic_tail','positive_weight','nonzero','bank_groups','step_probes','step_flips','backoffs')}
    totals.update(steps=len(on),peak_bytes=max(r['allocated'] for r in rows),
                  logp_error=max(r['max_error'] for r in rows),
                  lr_median=round(statistics.median(r['effective_lr'] for r in on),8) if on else None,
                  kl_median=round(statistics.median(r['step_kl'] for r in on),8) if on else None,
                  kl_max=max(r['step_kl'] for r in rows),batches_with_history=len(after),
                  role_gap=round(statistics.mean(r['with_guide']-r['without_guide'] for r in after),5) if after else None)
    return totals

def analyze(raw,pairs=(('D','A'),('M','D'),('M','P'),('P','D'),('M','A'))):
    before=raw['before']
    arms=raw['arms']
    check(before['transfer'],14)
    check(before['retention'],6)
    out=dict(before={k:rates(v) for k,v in before.items()},arms={},transfer_pairs={},retention_pairs={})
    for a,x in arms.items():
        new=check(x['transfer'],14)
        last=check(x['retention'],6)
        first,mid,second=[check(x[n],6) for n in ['first','mid','second']]
        rows=[dict(zip(raw['columns'],r,strict=True)) for r in x['train']]
        assert len(rows)==36
        order=x.get('order',list(range(6)))
        assert sorted(order)==list(range(6))
        c=stats(rows)
        c.update(tokens_until_last_batch=rows[-1]['tokens'],attempts=x['recorded_attempts'],
                 decisions_including_retries=x['decisions_including_retries'],
                 seconds=round(sum(x['stage_s'])+x['final_audit_s'],1))
        out['arms'][a]=dict(transfer=rates(new),retention=rates(last),total_wins=rates(new+last)['wins'],
            first=rates(first),mid=rates(mid),second=rates(second),cycle1_acquisition=contrast(first,before['retention']),
            cycle1_retention=contrast(mid,first),cycle2_acquisition=contrast(second,mid),
            cycle2_retention=contrast(last,second),final_vs_first=contrast(last,first),
            last_group_drift=[sum(i!=j for i,j in zip(l[order[-1]],h[order[-1]])) for l,h in [(first,mid),(second,last)]],
            cost=c,by_family=[stats([r for i,r in enumerate(rows) if order[i//3%6]==f]) for f in range(6)])
    for a,b in [(k,'before') for k in arms]+list(pairs):
        ref=before if b=='before' else arms[b]
        for metric in ('transfer','retention'):
            new,old=arms[a][metric],ref[metric]
            data=contrast(new,old)
            data['moves_by_family']=[
                [sum(x>y for x,y in zip(l,r)),sum(x<y for x,y in zip(l,r))]
                for l,r in zip(new,old)]
            net=data['net_family']
            data['excl_family_pp']=[round(100*(sum(net)-i)/(len(new[0])*5),2) for i in net]
            out[metric+'_pairs'][a+'-'+b]=data
    return out

if __name__=='__main__':
    src=Path(sys.argv[1]) if len(sys.argv)>1 else base/'recorded'/'summary.json'
    print(json.dumps(analyze(json.loads(src.read_text())),indent=2))
