"""One pair per task per fallback stream. Do not count repeated executions as new tasks."""
from pathlib import Path
import json

def load(path):
    return json.loads(path.read_text())

ALL=list(range(24))
OLD=[i for i in ALL if i%6<2]
LATE=[i for i in ALL if i%6>=2]

def compare(left,right,ix=ALL):
    assert len(left)==len(right)==24
    diff=[left[i]-right[i] for i in ix]
    return dict(n=len(ix),left=sum(left[i] for i in ix),right=sum(right[i] for i in ix),
                gained=diff.count(1),lost=diff.count(-1),pp=round(100*sum(diff)/len(ix),4))

def baseline(old):
    assert old['tags'][0]=='success'
    a=old['cells']['BG']['stage']
    return [int(a[f][i]=='0') for i in range(4) for f in range(6)]

def contrast(z,sources):
    result={'by_stream':{},'mechanism':{}}
    for stream,prior in sources.items():
        b=baseline(prior)
        rows={'B':b}
        for label,data in z['arms'].items():
            for level in (2,6):
                rows[label+str(level)]=data['tests'][f'{level}.{stream}']['wins']
        pairs={}
        for left,right in [('U6','B'),('C6','B'),('C6','U6'),('C2','U2')]:
            pairs[left+'-'+right]=compare(rows[left],rows[right])
        retention={}
        for name in ('U','C'):
            first=rows[name+'2']
            last=rows[name+'6']
            acquired=[i for i in OLD if not b[i] and first[i]]
            retention[name]=dict(early=compare(first,b,OLD),retained=compare(last,first,OLD),
                late_change=compare(last,first,LATE),late_start=compare(first,b,LATE),
                acquired=len(acquired),acquired_lost=sum(last[i]==0 for i in acquired))
        result['by_stream'][str(stream)]=dict(pairs=pairs,old=retention,
            family={k:[sum(v[f::6]) for f in range(6)] for k,v in rows.items()})
    for name,data in z['arms'].items():
        stages=data['stages']
        fields=['nonzero','high_active','reweighted','active_tokens','candidate_positions',
                'pre_extra','command_extra','total_variation','eligible','fallback','offered','took','tokens']
        result['mechanism'][name]=dict(updates=sum(a['update']['update'] for a in stages),
            **{k:sum(a['sample']['stats'][k] for a in stages) for k in fields})
    result['positive_both']=all(x['pairs'][k]['pp']>0 for x in result['by_stream'].values()
                                for k in ('C6-U6','C6-B'))
    return result

if __name__=='__main__':
    f=Path(__file__).resolve().parent
    z=load(f/'recorded/summary.json')
    prior={s:load(f.parent/d/'recorded/summary.json') for s,d in
           [(3128800,'phase312b'),(3129800,'phase312c')]}
    result=contrast(z,prior)
    (f/'recorded/comparison.json').write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')
    print(result)
