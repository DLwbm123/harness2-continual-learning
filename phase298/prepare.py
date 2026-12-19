"""Local preparation. No evaluation targets in either worker input."""
from pathlib import Path
from random import Random
import json, sys
from collections import Counter
from itertools import combinations

SOURCE = '6bda777c88d21e5a204703c1ee45597a8fa4f734'
SPLITS = '32c0164f945f242a036b6f6876d0e406995cc90e'
SEED = 29819


def prepare(root):
    d = root / 'data'
    db = json.loads((d / 'data.json').read_text())
    used = set()
    samples, references, counts, tools = [], {}, {}, []
    for i in range(4):
        group = set()
        for part,n in [('train',20),('test',48)]:
            src = json.loads((d / f'subset_{i}_{part}.json').read_text())
            ids = [a['id'] for a in src]
            counts[f'{part}{i}'] = len(ids)
            assert len(ids)==len(set(ids)) and used.isdisjoint(ids)
            used.update(ids)
            for a in src:
                assert all(t in db[a['id']]['system'] for t in a['tools'])
                group.update(a['tools'])
            subset = Random(SEED+10*i+(part=='test')).sample(ids,n)
            for k,idx in enumerate(subset):
                row = db[idx]
                c = row['conversations']
                assert c[0]['from']=='user' and c[1]['from']=='assistant'
                role = ('fit' if k<16 else 'probe') if part=='train' else 'eval'
                samples.append(dict(id=idx, task=i, role=role, prompt=row['system']+c[0]['value']))
                if part=='train':
                    references[idx]=c[1]['value']
        tools.append(group)
    assert len(used)==10500 and len(samples)==272
    train={s['prompt'] for s in samples if s['role']!='eval'}
    test={s['prompt'] for s in samples if s['role']=='eval'}
    assert train.isdisjoint(test)
    info=dict(counts=counts, seed=SEED, unique_ids=len(used), prompt_overlap=len(train&test),
              unique_eval_prompts=len(test), tools=[len(g) for g in tools],
              shared_names=[len(x&y) for x,y in combinations(tools,2)])
    for name,obj in [('inputs',samples),('feedback',references),('audit',info)]:
        (root / (name+'.json')).write_text(json.dumps(obj,ensure_ascii=False))
    print(info)


if __name__=='__main__':
    prepare(Path(sys.argv[1]))
