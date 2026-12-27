"""Aggregate numerical pairs per training scene."""
import json
from pathlib import Path
OUT=Path('output')

def load(name):return json.loads((OUT/name).read_text())

def cell(rows):
    result=dict(n=len(rows),changed={},ended={},opportunity={},goal={})
    for arm,index in zip('UVKS',range(4),strict=True):
        result['ended'][arm]=sum(r['ended'][index] for r in rows)
        result['changed'][arm]=sum(r['groups'][index]!=0 for r in rows)
    for target in ['opportunity','goal']:
        area=result[target]
        area['union']=sum(any(r[target]) for r in rows)
        for i,arm in enumerate('UVKS'):
            area[arm]=sum(r[target][i] for r in rows)
        for k in (0,1,3):
            gap=[r[target][2]-r[target][k] for r in rows]
            area['K-'+'UVKS'[k]]=dict(plus=gap.count(1),minus=gap.count(-1),
                                  distinct=sum(r['groups'][2]!=r['groups'][k] for r in rows))
    return result

def gather():
    t0=int(Path('start').read_text())
    end=int(Path('deadline').read_text())
    events=[json.loads(s) for s in Path('resources.jsonl').read_text().splitlines()]
    peak=max(x['bytes'] for x in events)
    assert int(Path('guard.exit').read_text())==0 and events[-1]['code']==0
    assert end-t0==7200 and t0<load('done.json')['at']<=events[-1]['at']<end and peak<10**9
    info=load('fixed.json')
    assert info['arms']=='UVKS' and info['starts']==list(range(0,info['n'],4))
    packets=[load(f'part{i}.json') for i in info['starts']]
    rows=[r for packet in packets for r in packet['records']]
    assert len(rows)==info['n']
    for r in rows:
        assert r['stage']==r['scene']//2 and r['stage'] in range(1,6)
        assert r['turn'] in range(13) and len(r['groups'])==4 and r['groups'][0]==0
        if r['stage']==1:assert r['groups'][2]==r['groups'][3]
        for k in ['opportunity','goal','ended']:
            assert len(r[k])==4 and set(r[k])<={0,1}
            assert len(set(zip(r['groups'],r[k])))==len(set(r['groups']))
    branches=sum(p['branches'] for p in packets)
    steps=sum(p['steps'] for p in packets)
    assert branches==sum(len(set(r['groups'])) for r in rows)
    assert steps==sum((r['turn']+1)*len(set(r['groups'])) for r in rows)
    return dict(n=len(rows),branches=branches,steps=steps,elapsed_s=events[-1]['at']-t0,
                disk_peak_sampled=peak,scenes=[cell([r for r in rows if r['scene']==i]) for i in range(2,12)])

if __name__=='__main__':print(json.dumps(gather(),allow_nan=False,separators=(',',':')))
