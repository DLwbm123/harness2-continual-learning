"""Blind first-service pool. No state values or action arguments are used."""
import sys,json,random
from collections import defaultdict
from pathlib import Path

HERE=Path(__file__).resolve().parent
ROOT=HERE.parent
OUT=ROOT/'runs'/HERE.name
sys.path.insert(0,str(ROOT/'phase210'))
from splitter import raw,exclusion,read,key,schema,OUT as OLD
sys.path.insert(0,str(ROOT/'phase114'))
from prepare import visible


def selection():
    seen,learned=exclusion()
    blocked=set()
    past=set()
    for name in ('pilot','replica','once','twice'):
        folder=OLD/name
        part=read(folder/'source.json')['split']
        data=read(folder/'inputs.json')
        for group in read(folder/'local_ids.json'):
            for i,j,k,h in group:
                spec=data['exam'][str(k)]
                past.add((spec['service'],spec['intent']))
                if part=='dev':
                    blocked.add((i,j))
        seen.update(key(v) for batch in data['cases'] for v in batch)
    assert len(blocked)==450
    specs,lookup=schema(raw('dev','schema'))
    pool=defaultdict(list)
    for i in range(1,21):
        for j,row in enumerate(raw('dev',f'dialogues_{i:03d}')):
            v=visible(row,specs,lookup)
            if (i,j) in blocked or not v or key(v) in seen:
                continue
            k=v['spec']
            spec=specs[k]
            if (spec['service'],spec['intent']) in learned:
                continue
            if not all(sum(f['service']==spec['service'] for f in row['turns'][2*t]['frames'])==1
                       for t in range(len(v['turns']))):
                continue
            seen.add(key(v))
            pool[k].append((i,j,dict(spec=k+3000,turns=v['turns'],prefix='')))
    blocks={k:random.Random(236000+k).sample(b,48) for k,b in sorted(pool.items()) if len(b)>=48}
    assert len(blocks)==13
    ids=[[[i,j,k+3000,0] for i,j,v in b] for k,b in blocks.items()]
    data=dict(exam={str(k+3000):specs[k] for k in blocks},cases=[[v for i,j,v in b] for b in blocks.values()])
    assert len({key(v) for b in data['cases'] for v in b})==624
    assert len({(i,j) for b in ids for i,j,_,_ in b}-blocked)==624
    meta=dict(split='dev',overlap=[(specs[k]['service'],specs[k]['intent']) in past for k in blocks],
              sizes=[len(pool[k]) for k in blocks],fields=[len(specs[k]['fields']) for k in blocks])
    return dict(inputs=data,local_ids=ids,source=meta)


if __name__=='__main__':
    objects=selection()
    folder=OUT/'initial'
    folder.mkdir(parents=True,exist_ok=False)
    for k,value in objects.items():
        (folder/(k+'.json')).write_text(json.dumps(value,ensure_ascii=False,separators=(',',':'))+'\n')
    print(objects['source'],sum(len(v['turns'])*n for b,n in zip(objects['inputs']['cases'],objects['source']['fields']) for v in b))
