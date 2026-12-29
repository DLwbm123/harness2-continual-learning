"""Only anonymous, replayable measurements leave the private execution directory."""
from collections import Counter
from pathlib import Path
from tokenizers import Tokenizer
import json
from common import OUT,load
from bank import batches,evidence,pairs_from,split
from split import room
from decisions import work,progress

def read_group(fit,items):
    records=[]
    cost=Counter()
    got=set()
    for h in range(4 if fit else 2):
        for side in (0,1):
            select=work(len(items),side,h)
            for off in range(0,len(select),8):
                files=[load(OUT/f'{int(fit)}.{side}.{h}.{a}.{off}.read') for a in range(4)]
                cost['moves']+=sum(q['steps'] for q in files)
                for i,rows in zip(select[off:off+8],zip(*(q['rows'] for q in files),strict=True),strict=True):
                    assert (h,i) not in got and all(r['i']==i for r in rows)
                    got.add((h,i))
                    scene=items[i][1]['scene'] if fit else items[i]['rec']['scene']
                    assert all(r['scene']==scene for r in rows)
                    row=dict(h=h,i=i,scene=scene,tokens=[r['tokens'] for r in rows],calls=[r['calls'] for r in rows])
                    cost.update(calls=sum(row['calls']),tokens=sum(row['tokens']))
                    if fit:
                        row['kind']=[r['kind'] for r in rows]
                        assert set(row['kind'])<={0,1,2,3}
                    else:
                        mapping={}
                        row['gain']=[r['gain'] for r in rows]
                        row['usable']=[r['usable'] for r in rows]
                        row['ended']=[r['ended'] for r in rows]
                        row['first']=[-1 if r['first'] is None else mapping.setdefault(r['first'],len(mapping)) for r in rows]
                        for r in rows:
                            assert 0<=r['usable']<=4 and (r['first'] is None)==(r['usable']==0)
                            assert r['first'] is None or r['first'] in items[i]['menus'][-1]
                            assert not any(r['gain'][r['usable']:])
                            assert 0<=progress(r['gain'])<=1+1e-7
                        assert all(r['first']!=s['first'] or r['gain'][0]==s['gain'][0] for r in rows for s in rows)
                    records.append(row)
    assert len(records)==len(items)*(4 if fit else 2)
    return records,cost

def main():
    start=load(Path('start'))
    assert load(Path('guard.exit'))==0 and load(Path('deadline'))==start+57600
    events=[json.loads(line) for line in Path('resources.jsonl').read_text().splitlines()]
    assert events[-1]['exit']=={'5':0,'7':0} and start<=events[0]['at']<=events[-1]['at']<start+57600
    cost=dict(bytes=max(r['bytes'] for r in events),seconds=events[-1]['at']-start)
    assert cost['bytes']<6000000000
    tok=Tokenizer.from_file('model/tokenizer.json')
    bank,rows,train_cost=batches(False,tok)
    out=evidence(bank)
    assert out==load(OUT/'results')
    trained=out['gate']['admitted']
    assert all(load(OUT/f'{s}.1.done')==dict(ok=1,trained=trained) for s in '57')
    peak=[load(OUT/(s+'.'+k+'.ok'))['sampled_peak_mib'] for s in '57' for k in
          (['a','b','c','check'] if trained else ['a','b'])]
    cost.update(peak_mib=max(peak),training=train_cost,active_words=sum(len(r['raw']) for r in rows if abs(r['adv'])>1e-7))
    out.update(split=load(Path('split.info')),resources=cost)
    assert (OUT/'trained.ok').exists()==trained
    if trained:
        cost['peak_mib']=max(cost['peak_mib'],load(OUT/'trained.ok')['sampled_peak_mib'])
        stamp=(OUT/'trained.ok').stat().st_mtime
        assert all((OUT/f'1.{b}.orig').stat().st_mtime>=stamp-1 for b in range(10))
        positions,_,cost['prefix']=batches(True,tok)
        teach=pairs_from(bank,out)
        out['contrast']=load(OUT/'contrast')
        out['recall'],cost['recall']=read_group(True,teach)
        out['trials'],cost['trials']=read_group(False,positions)
        layouts={}
        out['probe']=[dict(scene=i,stage=q['stage'],layout=layouts.setdefault(room(q['source']),len(layouts)))
                      for i,q in enumerate(split(True))]
        assert len(layouts)==out['split']['probe_rooms']
    else:
        assert not list(OUT.glob('1.*.orig')) and not list(OUT.glob('point*'))
    print(json.dumps(out,allow_nan=False,separators=(',',':')))

if __name__=='__main__':main()
