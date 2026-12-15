"""Blind split construction. No frame state, action argument or evaluation label is used."""
from collections import Counter,defaultdict
from pathlib import Path
import gzip,json,random,sys

HERE=Path(__file__).resolve().parent
ROOT=HERE.parent
OUT=ROOT/'runs'/HERE.name
sys.path.insert(0,str(ROOT/'phase71'))
from source import schema,normalize
PARTS={'dev':20,'test':34}
ALIASES='pilot replica lift stream bounded reference content forecast first second'.split()


def read(path):
    return json.loads(path.read_text())


def local(stage):
    return read(ROOT/'runs'/f'phase{stage}'/'inputs.json')


def raw(part,stem):
    with gzip.open(OUT/part/(stem+'.json.gz'),'rt') as f:
        return json.load(f)


def key(v):
    return tuple(normalize(now) for prev,now in v['turns'])


def exclusion():
    a=local(71)
    seen={key(c) for batch in a['batches'] for c in batch['cases']}|{key(c) for c in a['dev']}
    for stage in (114,120,123,125,128,131):
        seen.update(key(c) for g in local(stage)['groups'] for b in g for c in b)
    seen.update(key(c) for g in local(134)['fresh'] for b in g for c in b)
    for stage in (137,140,143):
        seen.update(key(c) for b in local(stage)['fresh'] for c in b)
    for stage,alias,field in ([(146,'','cases'),(146,'first','fresh'),(150,'','cases')]
            +[(153,n,'cases') for n in ('fresh','other','cross')]+[(169,n,'cases') for n in ALIASES]):
        path=OUT.parent/f'phase{stage}'/alias/'inputs.json'
        seen.update(key(c) for b in read(path)[field] for c in b)
    train=local(131)
    known={b[0]['spec'] for g in train['groups'] for b in g}
    learned={(train['specs'][k]['service'],train['specs'][k]['intent']) for k in known}
    assert len(learned)==9
    return seen,learned


def visible(row,specs,index,learned):
    turns=row['turns']
    first=None
    previous=-1
    for t in range(1,len(turns),2):
        calls=[(f['service'],f['service_call']['method']) for f in turns[t]['frames'] if f.get('service_call')]
        if not calls:
            continue
        if len(calls)!=1:
            return
        name,op=calls[0]
        if first is None:
            first=name
            start=tuple(normalize(v['utterance'][:700]) for v in turns[:t:2])
        if name==first:
            previous=t
            continue
        k=index.get((name,op))
        use=[h for h in range(0,t,2) if any(f['service']==name for f in turns[h]['frames'])]
        if (k is None or (name,op) in learned or not specs[k]['fields'] or not 1<=len(use)<=8
             or use[0]<=previous or use!=list(range(use[0],t,2))):
            return
        h=use[0]
        if not all(sum(f['service']==name for f in turns[i]['frames'])==1 for i in use):
            return
        v=dict(spec=k,turns=[[turns[i-1]['utterance'][:700],turns[i]['utterance'][:700]] for i in use],
               prefix='\n'.join(('Assistant: ' if u%2 else 'User: ')+a['utterance']
                                 for u,a in enumerate(turns[:h-1]))[-1200:])
        return k,h,v,start


def pool(part,excluded,learned):
    rows,lookup=schema(raw(part,'schema'))
    base={'dev':1000,'test':2000}[part]
    lookup={k:v+base for k,v in lookup.items()}
    specs={i+base:v for i,v in enumerate(rows)}
    result=defaultdict(list)
    users=set()
    for i in range(1,PARTS[part]+1):
        for j,d in enumerate(raw(part,f'dialogues_{i:03d}')):
            item=visible(d,specs,lookup,learned)
            if not item:
                continue
            k,h,v,start=item
            if key(v) in excluded or key(v) in users or start in excluded:
                continue
            users.add(key(v))
            result[k].append((i,j,h,v))
    return specs,result,users


def inventory():
    excluded,learned=exclusion()
    for part in PARTS:
        specs,blocks,users=pool(part,excluded,learned)
        excluded.update(users)
        print(part,len(users),len(blocks),sorted(map(len,blocks.values()),reverse=True))
        print('counts >=16',sum(len(v)>=16 for v in blocks.values()),'disjoint services',
              sum(len(v)>=16 and specs[k]['service'] not in {u for u,_ in learned} for k,v in blocks.items()))
        yield part,specs,blocks


def save(name,part,specs,chosen):
    dest=OUT/name
    assert not dest.exists() and len(chosen)>=10
    assert len({len(g) for g in chosen.values()})==1 and min(map(len,chosen.values()))>=16
    data=dict(exam={k:specs[k] for k in chosen},cases=[[v for i,j,h,v in b] for b in chosen.values()])
    ids=[[[i,j,k,h] for i,j,h,v in b] for k,b in chosen.items()]
    size=sum(map(len,ids))
    assert size==len({(i,j) for g in ids for i,j,k,h in g})==len({key(v) for g in data['cases'] for v in g})
    dest.mkdir()
    for path,d in [('inputs',data),('local_ids',ids),('source',dict(split=part))]:
        (dest/(path+'.json')).write_text(json.dumps(d,ensure_ascii=False,separators=(',',':'))+'\n')
    print(name,part,'ops',len(ids),'dialogues',size,'positions',
          sum(len(v['turns'])*len(specs[v['spec']]['fields']) for g in data['cases'] for v in g))


if __name__=='__main__':
    list(inventory())
