"""Classify locked paired outputs from public, pre-action state. No model or simulator calls."""
from collections import Counter
from pathlib import Path
import json
from tokenizers import Tokenizer
from select_action import nominate,load

def summarize():
    out=Path('output')
    assert Path('guard.exit').read_text().strip()=='0' and (out/'done.json').is_file()
    plan=load(out/'fixed.json')
    tok=Tokenizer.from_file('model/tokenizer.json')
    cases=nominate(tok)
    rows=[r for x in plan['starts'] for r in load(out/f'part{x}.json')['records']]
    assert len(cases)==len(rows)==plan['n'] and plan['arms']=='UVKS'
    bins=[{k:Counter() for k in ('empty','held')} for _ in range(10)]
    for c,r in zip(cases,rows,strict=True):
        assert all(c[k]==r[k] for k in ['stage','scene','turn'])
        order=list(dict.fromkeys(c['commands']))
        assert r['groups']==[order.index(a) for a in c['commands']]
        b=bins[c['scene']-2]['held' if c['state']['held'] is not None else 'empty']
        u,k=r['opportunity'][0],r['opportunity'][2]
        x,y=r['goal'][0],r['goal'][2]
        b.update(n=1,distinct=int(r['groups'][0]!=r['groups'][2]),U=u,K=k,
                 plus=int(k>u),minus=int(k<u),U_word=x,K_word=y,U_both=x*u,K_both=y*k)
    return bins

if __name__=='__main__':print(json.dumps(summarize(),allow_nan=False,separators=(',',':')))
