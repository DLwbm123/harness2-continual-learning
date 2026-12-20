"""Summarize anonymous paired outcomes. Run offline after all checkpoints finish."""
from collections import Counter
from pathlib import Path
import json

def load(f):
    return json.loads(f.read_text())

def aggregate(d):
    out=d/'output'
    record=d/'record'
    done=load(out/'done0.json')
    assert done['cells']==15 and done['episodes']==294
    stats=[]
    heads=[]
    for n in [7,14,21,28]:
        row=load(out/f'train-joint-{n:02d}.json')
        heads.append(dict(n=n,rank=row['rank'],norm=row['norm'],examples=row['rows'],
                 selected=len(row['saved']),directions=row['directions']))
    for pct in (0,25,50,75,100):
        for arm in ['base','memory','joint']:
            name=f'{pct:03d}-{arm}'
            cell=load(out/(name+'.json'))
            meta=cell['summary']
            items=cell['items']
            report=load(record/(name+'-report.json'))['pooled']
            assert all(report[key]==meta[key] for key in ('fsr','amr'))
            assert [v['id'] for v in items]==list(range(14))
            errors=Counter()
            skips=repeat=0
            for i,item in enumerate(items):
                rec=load(record/(name+'-'+str(i)+'.json'))
                score=rec['score']
                assert not score['infrastructure_errors'] and not score.get('agent_exception')
                atoms=[a for a in score['atom_scores'] if a['applicable']]
                assert len(atoms)==item['total'] and sum(a['correct'] for a in atoms)==item['correct']
                errors[score['status']]+=1
                calls=[v for v in item['actions'] if v]
                skips+=int(not calls)
                repeat+=int(len(calls)>len(set(calls)))
            stats.append(dict(arm=arm,checkpoint=pct,fsr=meta['fsr'],amr=meta['amr'],
                         full=[v['ok'] for v in items],correct=[v['correct'] for v in items],
                         applicable=[v['total'] for v in items],flips=meta['changes'],
                         retrieved=sum(v['context']>0 for v in items),
                         stopped=sum(v['terminated'] for v in items),empty=skips,
                         repeats=repeat,status=dict(errors)))
    exits=[int(f.read_text()) for f in sorted(d.glob('exit*'))]
    assert exits and exits[-1]==0
    done.update(device=load(d/'budget.json')['device'],exits=exits,
                sampled_max_bytes=max(json.loads(l)['bytes'] for l in (d/'increment.jsonl').read_text().splitlines()),
                root_delta=max(json.loads(l)['used'] for l in (d/'storage.jsonl').read_text().splitlines())-int((d/'baseline').read_text()))
    return dict(resources=done,heads=heads,cells=stats)

if __name__=='__main__':
    import sys
    print(json.dumps(aggregate(Path(sys.argv[1])),ensure_ascii=False))
