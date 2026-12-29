"""Audit completeness and preselection after the final grader exits. Only anonymous data are exported."""
from pathlib import Path
from collections import Counter
from common import OUT,load
from interface import jobs,expected_prefix
from split import room,COUNTS
import json

def collect():
    start=load(Path('start'))
    assert load(Path('guard.exit'))==0 and load(Path('deadline'))==start+57600
    events=[json.loads(v) for v in Path('resources.jsonl').read_text().splitlines()]
    assert start<=events[0]['at']<=events[-1]['at']<start+57600 and events[-1]['exit']=={'5':0,'7':0}
    peak=max(v['bytes'] for v in events)
    assert peak<6000000000
    gpu=[]
    for slot in '57':
        assert load(OUT/f'{slot}.1.done')['ok']==1
        for section in ('start','finish','end'):
            val=load(OUT/f'{slot}.{section}.ok')['sampled_peak_mib']
            if section=='end':assert val==0
            gpu.append(val)
    cut=[max((OUT/f'{s}.{part}.ok').stat().st_mtime for s in '57') for part in ('start','finish')]
    split=load(Path('sets.json'))
    meta=load(Path('split.info'))
    assert meta['excluded']==594 and len(split)==40
    assert tuple(Counter(p['stage'] for p in split)[j] for j in range(6))==COUNTS
    layouts={}
    record=[]
    costs=Counter()
    for b in range(5):
        plan=load(OUT/f'{b}.plan')
        costs.update(plan['cost'])
        for i,row in enumerate(plan['rows']):
            uid=8*b+i
            assert row['uid']==uid
            spec=split[uid]
            t=spec['stage']
            layout=layouts.setdefault(room(spec['source']),len(layouts))
            trials=row['cases']
            assert all(e['o'] in ([0,0],[0,1],[1,0],[1,1]) for e in trials)
            assert [e['turn'] for e in trials]==sorted(set(e['turn'] for e in trials))
            found=next((e for e in trials if e['o'][0]!=e['o'][1]),None)
            p=row['point']
            if p:
                assert found==dict(turn=p['turn'],o=p['o']) and p['turn']<13
                assert p['turn']<len(row['actions']) and row['actions'][p['turn']]==p['original']
            else:assert found is None
            record.append(dict(uid=uid,stage=t,layout=layout,prefix=len(row['actions']),
                               tried=len(trials),cut=row['cut'],turn=p['turn'] if p else -1,
                               difference=p['o'][1]-p['o'][0] if p else 0))
            costs.update(prefix_steps=len(row['actions']),prefix_tokens=row['stats']['outputs'],
                         prefix_fallback=row['cut'])
    assert len(layouts)==meta['layouts'] and len(record)==40 and sum(x['tried'] for x in record)==costs['pairs']
    grades=[]
    visited=set()
    for side in (0,1):
        for b,h,arm in jobs(side):
            base=f'{b}.{h}.{arm}'
            assert (OUT/(base+'.play')).stat().st_mtime>=cut[0]-1
            assert (OUT/(base+'.grade')).stat().st_mtime>=cut[1]-1
            planned=load(OUT/f'{b}.plan')['rows']
            results=load(OUT/(base+'.grade'))
            assert len(results)==8
            for i,r in enumerate(results):
                sig=r['uid'],h,arm
                assert sig not in visited and r['uid']==b*8+i
                visited.add(sig)
                assert r['win'] in (0,1) and 1<=r['steps']<=50
                assert r['forced']==len(expected_prefix(planned[i],arm))
                assert 0<=r['fallback']<=r['steps']-r['forced']<=r['tries']<=5*(r['steps']-r['forced'])
                grades.append(dict(r,h=h,arm=arm))
                costs.update(rollout_tokens=r['outputs'],path_steps=r['steps'],fallback=r['fallback'])
    assert len(grades)==240
    return dict(split=meta,decisions=record,grades=grades,
                cost=dict(costs,seconds=events[-1]['at']-start,bytes=peak,peak_mib=gpu,
                          prefix_time=cut[0]-start,seal_time=cut[1]-start))

if __name__=='__main__':print(json.dumps(collect(),allow_nan=False,separators=(',',':')))
