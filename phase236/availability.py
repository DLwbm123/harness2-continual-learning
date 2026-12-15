"""Upper bounds for unused later services in SGD train, without reading state values."""
from collections import Counter,defaultdict
import gzip
import json
from split import OLD
from splitter import exclusion,schema,read,ALIASES


def doc(name):
    with gzip.open(OLD.parent/'phase71'/'train'/(name+'.json.gz'),'rt') as f:
        return json.load(f)


def inventory():
    _,learned=exclusion()
    first=[OLD.parent/f'phase{n}' for n in (114,120,123,125,128,131,134,137,140,143,146,150)]
    later=[OLD.parent/'phase146'/'first']+[OLD.parent/'phase153'/k for k in ('fresh','other','cross')]
    later+=[OLD.parent/'phase169'/k for k in ALIASES]
    used={(i,j) for p in first+later for b in read(p/'local_ids.json') for i,j,*a in b}
    used.update((i,j) for n in (128,131) for b in read(OLD.parent/f'phase{n}'/'train_ids.json') for i,j,*_ in b)
    specs,lookup=schema(doc('schema'))
    total=defaultdict(Counter)
    for i in range(1,128):
        for j,row in enumerate(doc(f'dialogues_{i:03d}')):
            if (i,j) in used:
                continue
            services=set()
            for turn in row['turns'][1::2]:
                calls=[(f['service'],f['service_call']['method']) for f in turn['frames'] if f.get('service_call')]
                if len(calls)>1:
                    break
                if not calls or calls[0][0] in services:
                    continue
                name=calls[0]
                services.add(name[0])
                if len(services)<3:
                    continue
                if name in lookup and name not in learned and specs[lookup[name]]['fields']:
                    total[len(services)][name]+=1
    answer=dict(excluded_rows=len(used),counts={})
    for position,c in sorted(total.items()):
        answer['counts'][position]=dict(total=sum(c.values()),ops_at_least_16=sum(v>=16 for v in c.values()),
                                           widths=sorted(c.values(),reverse=True))
    return answer


if __name__=='__main__':
    result=inventory()
    print(result)
    from split import HERE
    (HERE/'recorded'/'available.json').write_text(json.dumps(result)+'\n')
