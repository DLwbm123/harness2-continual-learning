"""Optional post-run aggregate to explain failures. Never imported by inference."""
from collections import Counter
import json
from pathlib import Path
import sys

def cover(root):
    assert (root/'output/done0.json').is_file()
    sys.path.insert(0,str(root))
    from evobench.runner import Dataset, stable_order
    ds=Dataset(root/'input')
    family,=ds.family_ids()
    tasks=stable_order(ds.instances(family,'test'),family,0)
    assert len(tasks)==14
    def key(item):
        return (item['tool_id'],json.dumps(item.get('arguments') or {},sort_keys=True))
    result={}
    for arm in ['base','memory','joint']:
        counts=Counter()
        for i,item in enumerate(tasks):
            data=json.loads((root/'record'/f'100-{arm}-{i}.json').read_text())
            assert data['score']['instance_id']==item['instance_id']
            events=data['trajectory']['events']
            expected=Counter(key(c) for c in item['expected_tool_calls'])
            actual=Counter(key(e['tool_call']) for e in events if e.get('tool_call') and not e.get('error'))
            missing=expected-actual
            extra=actual-expected
            counts['tasks']+=1
            counts['required']+=sum(expected.values())
            counts['matched']+=sum((expected & actual).values())
            counts['missing_any']+=bool(missing)
            counts['extra_any']+=bool(extra)
            counts['missing_and_extra']+=bool(missing and extra)
            counts['exact_multiset']+=not (missing or extra)
        result[arm]=dict(counts)
    return result

if __name__=='__main__':
    print(json.dumps(cover(Path(sys.argv[1]))))
