"""Recover preselected public training states without reading any evaluation records."""
from pathlib import Path
from collections import defaultdict,Counter
import json
from tokenizers import Tokenizer
from common import load,OUT
from memory import Memory,candidates,package
from rules import decision,draw
from observations import parse

ACTIVE=(3,4,5)

def modes(c,r,z,rows,tok):
    first=package(c,r,z,tok)
    u=c['commands'][0]
    matches=[row for row in rows if row['t']==r['turn'] and row['i']//4==r['scene']%4
             and tok.decode(row['ids'][:row['start']],skip_special_tokens=False)==c['prompts'][-1]
             and parse(row,tok)['act']==u]
    assert matches
    raw=min(matches,key=lambda w:w['i'])
    end=raw['start']+raw['first']
    raw_prefix=raw['ids'][:end]
    actual=raw['ids'][end:]
    phrase=tok.decode(actual,skip_special_tokens=False)
    assert phrase.strip()==u
    left=phrase[:phrase.index(u)]
    right=phrase[phrase.index(u)+len(u):]
    k=c['commands'][z['proposed']]
    suffix=tok.encode(left+k+right,add_special_tokens=False).ids
    assert tok.decode(raw_prefix+suffix,skip_special_tokens=False).endswith(left+k+right)
    seq=[suffix,actual] if z['d']>0 else [actual,suffix]
    assert all(len(raw_prefix)+len(v)<=6144 and v for v in seq)
    return first,dict(prefix=raw_prefix,cmd=seq)

def rebuild():
    tok=Tokenizer.from_file('model/tokenizer.json')
    train=load(Path('train.json'))
    hold=set()
    examples={}
    active=defaultdict(list)
    counts=Counter()
    for arm in '1023':
        memory=Memory()
        for j in range(6):
            k=f'{arm if j else "0"}.{j}'
            rows=load(OUT/(k+'.rows'))
            cases=candidates(memory,rows,train[j],tok,j)
            locked=load(OUT/(k+'.prior'))
            assert locked['records']==[dict(c['rec'],commands=list(c['commands'])) for c in cases]
            assert locked['draw']==draw([c['rec'] for c in cases],j)
            records=load(OUT/(k+'.review'))['feedback']
            selected=[cases[i] for i in locked['draw']]
            for c,r in zip(selected,records,strict=True):
                assert dict(c['rec'],o=r['o'])==r
                info=decision('1' if arm=='1' else '3',r)
                if info['reason']!='taught':continue
                name=(j,r['scene'],c['history'])
                if arm=='1':
                    hold.add(name)
                    active[j].append(modes(c,r,info,rows,tok))
                    continue
                counts['raw']+=1
                if name in hold:
                    counts['in_fit']+=1
                    continue
                if name in examples:
                    counts['duplicate']+=1
                    continue
                views=modes(c,r,info,rows,tok)
                examples[name]=dict(src=arm,stage=j,scene=r['scene'],case=c,views=views,o=r['o'],
                                    preferred=info['proposed'] if info['d']>0 else 0)
            memory.update(rows,train[j],records,tok)
    bank=list(examples.values())
    assert set(active)==set(ACTIVE) and sum(map(len,active.values()))==len(hold)==7
    assert len(bank)==counts['raw']-counts['in_fit']-counts['duplicate'] and 0<len(bank)<=128
    counts.update(kept=len(bank),scenes=len({r['scene'] for r in bank}))
    assert {v['stage'] for v in bank}==set(range(1,6))
    return bank,active,dict(counts)

if __name__=='__main__':
    bank,active,counts=rebuild()
    print(counts,dict(Counter(r['stage'] for r in bank)))
