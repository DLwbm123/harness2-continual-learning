"""Aggregate end-state checks after sealing and independent replay. No scores are read by training."""
from collections import Counter
from pathlib import Path
import json

def trace(x,win):
    ep=x['episode']
    goal=ep['obs'][0].rsplit('Your task is to:',1)[1].lower().strip(' .!').split()
    assert goal[1]=='two'
    word,dst=goal[2],goal[-1]
    seen=set()
    put=set()
    placed={}
    second=None
    undo=False
    for j,cmd in enumerate(ep['acts']):
        a=cmd.split()
        if len(a)<3 or a[1]!=word:continue
        k=tuple(a[1:3])
        if a[0]=='take':
            seen.add(k)
            if len(seen)>=2 and second is None:second=j
            if k in placed:undo=True
            placed.pop(k,None)
        if a[0] in ('put','move') and k in seen:
            placed[k]=tuple(a[-2:])
            put.add(k)
    on_target=[u for u in placed.values() if u[0]==dst]
    together=max(Counter(on_target).values(),default=0)>=2
    fix=x['rescue']
    return dict(won=win,correct_pair=int(together),disagree=int(together!=win),
        after_two=int(len(put)>=2),withdrawn=int(len(put)>=2 and not win and len(placed)<2 and undo),
        wrong=int(len(put)>=2 and not win and len(placed)>=2 and len(on_target)<2),
        separate=int(len(put)>=2 and not win and len(on_target)>=2 and not together),
        never_needed=int(win and not fix),early=int(win and bool(fix) and second is not None and min(fix)<second),
        late=int(win and bool(fix) and second is not None and min(fix)>=second),
        final=int(win and x['n']-1 in fix))

def public(root):
    read=lambda k:json.loads((root/'output'/(k+'.json')).read_text())
    assert (root/'sealed').is_file() and (root/'evaluated').is_file()
    rows=read('grade')['rows']
    assert len(rows)==399
    z={}
    for model in dict.fromkeys(v['net'] for v in rows):
        raw=read('review_'+model)['rows']
        runs={(v['q'],v['rep']):v for v in raw if v['panel']=='E' and v['net']==model}
        checks=[]
        for row in rows:
            if row['net']!=model or row['panel']!='E':continue
            x=runs[row['q'],row['r']]
            assert len(x['rescue'])==row['repairs'] and x['n']==row['n']
            check=trace(x,row['win'])
            assert check['after_two']==int(row['put']==2)
            checks.append(check)
        assert len(checks)==len(runs)==27
        z[model]={k:sum(x[k] for x in checks) for k in checks[0]}
    return z

if __name__=='__main__':
    print(json.dumps(public(Path('.'))))
