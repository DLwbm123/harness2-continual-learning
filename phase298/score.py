"""Local-only reference scoring. Only aggregate results may leave this side."""
import ast
import json
import math
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path
import numpy as np


def author_style(text):
    # Match the authors' retrieval construction, including last-write wins for repeats.
    table=defaultdict(dict)
    for name,fields in re.findall(r"(\w+)\s*\((.*?)\)",text,re.S):
        for part in re.split(r",(?![^\(]*\))",fields):
            if '=' in part:
                k,v=part.split('=',1)
                table[name][k.strip()]=v.strip()
    return dict(table)


def balanced(s):
    """Fields at top level, keeping quoted strings and nested JSON intact."""
    escaped=False
    quote=None
    stack=[]
    start=0
    last_open=None
    for i,ch in enumerate(s):
        if quote:
            if escaped:
                escaped=False
            elif ch=='\\':
                escaped=True
            elif ch==quote:
                quote=None
        elif ch in '"\'':
            quote=ch
        elif ch in '([{':
            if ch=='(' and not stack:
                last_open=i-start
            stack.append(ch)
        elif ch in ')]}':
            if not stack or '([{'.index(stack.pop())!=')]}'.index(ch):
                raise ValueError
        elif ch==',' and not stack:
            yield s[start:i],last_open
            start=i+1
            last_open=None
    if quote or stack:
        raise ValueError
    if s[start:].strip():
        yield s[start:],last_open


def canonical(val):
    val=val.strip()
    if not val:
        raise ValueError
    for parse in (json.loads,ast.literal_eval):
        try:
            x=parse(val)
            return json.dumps(x,sort_keys=True,ensure_ascii=False,allow_nan=False,separators=(',',':'))
        except (SyntaxError,ValueError,TypeError,OverflowError,RecursionError):
            continue
    return 'raw:'+val


def full(text):
    text=text.strip()
    if not text.startswith('[') or not text.endswith(']'):
        return None
    calls=[]
    try:
        for arg,left in balanced(text[1:-1]):
            arg=arg.rstrip()
            if left is None or not arg.endswith(')'):
                return None
            name=arg[:left].strip()
            if not name:
                return None
            pairs=[]
            for field,_ in balanced(arg[left+1:-1]):
                k,v=field.split('=',1)
                if not k.strip():
                    return None
                pairs.append((k.strip(),canonical(v)))
            calls.append((name,tuple(sorted(pairs))))
    except (ValueError,RecursionError):
        return None
    return sorted(calls) if calls else None


def compare(answer,label):
    gold=full(label)
    decoded=full(answer)
    hit=gold==decoded if gold is not None else label.strip()==answer.strip()
    p=author_style(answer)
    q=author_style(label)
    c=Counter(n=1,correct=int(hit),fallback=int(gold is None),unparsed=int(decoded is None),
              exact_text=int(label.strip()==answer.strip()),tools=len(q))
    for k,fields in q.items():
        c['tool_hits']+=int(k in p)
        c['args']+=len(fields)
        for a,b in fields.items():
            c['arg_hits']+=int(a in p.get(k,{}))
            c['value_hits']+=int(p.get(k,{}).get(a)==b)
    return c


def paired(a,b):
    assert len(a)==len(b) and len(a)>0
    d=np.array(a,dtype=int)-np.array(b,dtype=int)
    good=int(sum(d==1))
    bad=int(sum(d==-1))
    n=len(d)
    m=good+bad
    rng=np.random.default_rng(29819)
    # Equivalent to 20k paired resamples on i.i.d. items (not training sequences).
    draws=rng.multinomial(n,[good/n,bad/n,(n-m)/n],size=20000)
    ci=np.percentile((draws[:,0]-draws[:,1])*100/n,[2.5,97.5])
    prob=min(1.,2*sum(math.comb(m,i) for i in range(min(good,bad)+1))/(2**m))
    return dict(n=n,gained=good,lost=bad,pp=round(100*(good-bad)/n,4),
                paired95_pp=[round(float(v),4) for v in ci],two_sided_exact=round(prob,7))


def score(src):
    answers=json.loads((src/'data/data.json').read_text())
    rows=json.loads((src/'inputs.json').read_text())
    root=src/'received'
    def batch(name,task):
        path=root/(name+'.json')
        test=[r['id'] for r in rows if r['task']==task and r['role']=='eval']
        obj=json.loads(path.read_text())
        preds=obj['responses']
        assert len(test)==48 and [r['id'] for r in preds]==test
        totals=Counter()
        flags=[]
        for rec in preds:
            label=answers[rec['id']]['conversations'][1]['value']
            row=compare(rec['text'],label)
            totals.update(row)
            flags.append(row['correct'])
        totals['truncated']=sum(p['stop']=='length' for p in preds)
        return dict(totals),flags
    summary={}
    records={}
    arms=['base','useq','uslow','ufast','ujoint','gseq','gslow']
    for arm in arms:
        rec={}
        stats={}
        for mark in ['acquired','final']:
            names=[f'base{j}' if arm=='base' else f'{arm}{j if mark=="acquired" else 3}_{j}' for j in range(4)]
            if not all((root/(n+'.json')).is_file() for n in names):
                break
            values=[batch(n,j) for j,n in enumerate(names)]
            rec[mark]=sum([v[1] for v in values],[])
            groups=[v[0] for v in values]
            c=Counter()
            for g in groups:
                c.update(g)
            stats[mark]=dict(groups=groups,total=dict(c))
        if len(stats)<2:
            continue
        records[arm]=rec
        a=rec['acquired']
        b=rec['final']
        stats['forgetting_pp']=round(100*(sum(a[:144])-sum(b[:144]))/144,4)
        stats['old_change']=paired(b[:144],a[:144])
        stats['gain_vs_frozen']=paired(a,records['base']['final'])
        stats['end_vs_frozen']=paired(b,records['base']['final'])
        summary[arm]=stats
    pairs={}
    for left,right in [('uslow','useq'),('ujoint','ufast'),('ujoint','useq'),
                       ('ujoint','uslow'),('gslow','gseq'),('gslow','uslow'),('gseq','useq')]:
        if left in records and right in records:
            pairs[left+'-'+right]=paired(records[left]['final'],records[right]['final'])
    return dict(results=summary,paired=pairs)


if __name__=='__main__':
    print(json.dumps(score(Path(sys.argv[1])),ensure_ascii=False,indent=2))
