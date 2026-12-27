"""Feasibility only. Can older tasks forecast a new goal-related interaction?
Needs observations.py in the code path. Never consumes native outcomes or actor test files."""
from collections import defaultdict,Counter
from pathlib import Path
from math import fsum
import json
from observations import parse,novelty

def features(cmd,words,attempted):
    fields=cmd.lower().split()
    verb=fields[0]
    noun=fields[2] if fields[:2]==['go','to'] else fields[1] if len(fields)>1 else ''
    general=(verb,noun in words,cmd in attempted)
    return [(verb,),general,general+(noun,)]

class History:
    def __init__(self):
        self.n=Counter()
        self.positive=Counter()
    def score(self,keys):
        p=(self.positive[()]+1)/(self.n[()]+2)
        z=[p]
        for k in keys:
            p=(self.positive[k]+2*p)/(self.n[k]+2)
            z.append(p)
        return z
    def update(self,batch):
        for keys,y in batch:
            for k in [(),*keys]:
                self.n[k]+=1
                self.positive[k]+=y

def labels(records,tokenizer):
    paths=defaultdict(dict)
    for row in records:
        r=parse(row,tokenizer)
        r['input']=tuple(row['ids'][:row['start']])
        paths[r['i']][r['t']]=r
    for i,path in paths.items():
        seen=set()
        tried=set()
        for t,r in sorted(path.items()):
            if t-1 not in path:seen.clear();tried.clear()
            seen.update(r['menu'])
            if t<=12 and r['gain']==0 and t+1 in path:
                x=features(r['act'],r['words'],tried)
                y=int(novelty(path[t+1]['menu'],seen,r['words'])['goal_word'])
                yield i//4,r['input'],r['act'],x,y
            tried.add(r['act'])

def group_metrics(records):
    def rates(i,items):
        return round(fsum((x[0][i]-x[1])**2 for x in items)/len(items),6)
    if not records:return None
    valid=[]
    multi=0
    skipped=0
    bins=defaultdict(dict)
    for scores,y,scene,prefix,action in records:
        bucket=bins[scene,prefix]
        if action in bucket and bucket[action]!=(scores,y):bucket[action]=None
        else:bucket[action]=(scores,y)
    for bucket in bins.values():
        if len(bucket)<2:continue
        multi+=1
        if None in bucket.values():
            skipped+=1
            continue
        pos=[p for p,y in bucket.values() if y]
        neg=[p for p,y in bucket.values() if not y]
        if not pos or not neg:continue
        valid.append([(x,y) for x in pos for y in neg])
    def ranking(i):
        correct=[]
        ties=[]
        for pairs in valid:
            diffs=[(x[i]>y[i])-(x[i]<y[i]) for x,y in pairs]
            correct.append(.5+.5*sum(diffs)/len(diffs))
            ties.append(diffs.count(0)/len(diffs))
        if not correct:return None
        return dict(accuracy=round(fsum(correct)/len(correct),6),ties=round(fsum(ties)/len(ties),6))
    return dict(n=len(records),positives=sum(r[1] for r in records),distinct_action_prefixes=multi,
                excluded=skipped,mixed_prefixes=len(valid),
                estimates={label:dict(brier=rates(i,records),pairs=ranking(i))
                           for i,label in enumerate(('rate','verb','context','noun'))})

def run(directory,slot,tok):
    hist=History()
    out=[]
    full=[]
    for j in range(6):
        src=slot if j else '5'
        rows=json.loads((directory/f'{src}.{j}.rows').read_text())
        later=[]
        stage=[]
        for scene,prefix,cmd,keys,y in labels(rows,tok):
            if j:
                # The outcome enters only after prediction. No current-family update.
                scores=hist.score(keys)
                stage.append((scores,y,j*2+scene,prefix,cmd))
            later.append((keys,y))
        hist.update(later)
        if j:
            out.append(group_metrics(stage))
            full.extend(stage)
    return dict(all_later=group_metrics(full),by_family=out)

def main():
    from tokenizers import Tokenizer
    tok=Tokenizer.from_file('model/tokenizer.json')
    assert all(Path(f'output/{s}.trained').exists() for s in '57')
    past=Path('../trial315/output')
    print(json.dumps({k:run(p,s,tok) for k,p,s in [('U',past,'5'),('C',past,'7'),
        ('F',Path('output'),'5'),('H',Path('output'),'7')]},separators=(',',':'),allow_nan=False))

if __name__=='__main__':main()
