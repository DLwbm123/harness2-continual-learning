"""Read completed markers only. Neither actions, model outputs, token IDs nor prompts are returned."""
from pathlib import Path
import math
import json
from common import N,LIMIT,OUT,ORDERS,load,tag

def verify(slot,stage,record):
    s=record['sample']
    z=s['stats']
    u=record['update']
    assert s['stage']==u['stage']==stage and s['family']==u['family']==ORDERS[slot][stage]
    assert N<=z['decisions']<=N*LIMIT and 0<=z['eligible']<=z['decisions']
    assert z['eligible']+z['fallback']+z['unaligned']==z['decisions']
    assert 0<=z['eligible_gain']<=z['proxy_sum']+.000001<=N+.000001
    assert z['eligible']<=z['command_tokens']<=48*z['eligible']
    assert z['decisions']<=z['tries']<=2*z['decisions']
    assert 0<=u['active']==z['nonzero']<=z['eligible'] and u['update']==(u['active']>0)
    assert 0<=z['took']<=z['offered']<=N
    assert 0<=z['high_active']<=min(z['nonzero'],z['high_command_prob'])<=z['eligible']
    if z['eligible']:
        assert 0<=u['error_mean']<=.15 and u['error_mean']<=u['error_max']<=1.5
    if u['update']:
        assert u['norm']>0 and u['change_norm']>0 and 1<=u['changed_tensors']<=32
        assert 0<=u['response']['mean_kl']<=.02 and 0<=u['halvings']<=4
    if stage:
        for name in ('repeat','inherited'):
            a=s['shadow'][name]
            assert 0<=a['changed']<=a['pairs']<=N
        if u['carry']:
            assert 0<=u['carry']['flips']<=u['carry']['tokens'] and u['carry']['mean_kl']>=0
    for k in ('sample','update'):
        assert record[k]['seconds']>0 and record[k+'_usage']['elapsed']>=record[k]['seconds']

def gather(full=True):
    start=int(Path('start').read_text())
    end=int(Path('deadline').read_text())
    logs=[json.loads(s) for s in Path('resources.jsonl').read_text().splitlines()]
    peak=max(x['bytes'] for x in logs)
    code=int(Path('guard.exit').read_text())
    assert end==start+21600
    if full:
        assert code==0 and all(v==0 for v in logs[-1]['exit'].values())
        assert 0<peak<39_000_000_000 and start<logs[-1]['at']<end
        assert all(start<load(OUT/(slot+'.done'))['at']<end for slot in ORDERS)
    result=dict(exit=code,seconds=round(logs[-1]['at']-start,2),storage_peak_sampled=peak,stages={})
    scores={}
    completed=[]
    for slot,order in ORDERS.items():
        name=''.join('PC'[q] for q in order)
        records=[]
        result['stages'][name]=records
        for stage in (0,1):
            key=tag(slot,stage)
            if not full and not (OUT/(key+'.update.ok')).exists():break
            z={}
            for label in ('sample','update'):
                path=OUT/(key+'.'+label)
                z[label]=load(path)
                z[label+'_usage']=load(OUT/(path.name+'.ok'))
            verify(slot,stage,z)
            records.append(z)
        mark=OUT/(slot+'.trained')
        if mark.exists():completed.append(load(mark)['at'])
        if (OUT/(slot+'.score.ok')).exists():
            a=load(OUT/(slot+'.score'))
            expected=[f'{f}/held/{i}' for i in range(2) for f in range(6)][:8]
            assert [x['id'] for x in a['rows']]==expected
            assert all(x['win'] in (0,1) and 0<=x['fallback']<=x['steps']<=50 for x in a['rows'])
            scores[name]=dict(wins=[x['win'] for x in a['rows']],fallback=[x['fallback'] for x in a['rows']],
                              steps=[x['steps'] for x in a['rows']],seconds=a['seconds'],
                              usage=load(OUT/(slot+'.score.ok')))
    enrolled=len(completed)==2 and max(completed)<=end-2700
    if full:assert len(completed)==2 and len(scores)==(2 if enrolled else 0)
    result['eligible_for_evaluation']=enrolled
    result['completed_evaluations']=len(scores)
    if len(scores)==2:result['scores']=scores
    return result

if __name__=='__main__':print(json.dumps(gather(),separators=(',',':'),allow_nan=False))
