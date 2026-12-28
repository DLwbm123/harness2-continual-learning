"""Descriptive decomposition. None of these statistics changes the predeclared decision."""
from pathlib import Path
from collections import Counter,defaultdict
from math import fsum,isclose
from statistics import mean
import json
from compare import NAMES,ids,layer,change,scene,EPS

def form(p):
    if p['S']==p['K']:return 'same'
    if p['K']==0:return 'restored_U'
    if p['S']==0:return 'new_override'
    return 'replaced_override'

def weighted(g,mode):
    sizes=Counter()
    for d,n in g['hist']:
        sizes[layer(d)]+=n
        if mode=='one':yield d,None,n/g['n']
    if mode=='one':return
    samples=Counter(layer(d) for d,_ in g['sampled'])
    for d,streams in g['sampled']:
        assert len(streams)==2
        for paths in streams:
            yield d,paths,sizes[layer(d)]/(g['n']*samples[layer(d)]*2)

def diagnose(data,coverage):
    b=[g for g in data['groups'] if g['role']=='B' and g['n']]
    marks={z['first']+k:z for z in coverage if z['role']=='B' for k in range(2)}
    assert len(marks)==16
    for tag in ('decisions','fallback','unaligned'):
        assert sum(r[tag] for r in coverage)==data['cost']['actor'][tag]
    actor={role:{k:sum(s[k] for s in coverage if s['role']==role)
                 for k in ('decisions','fallback','unaligned','intact','after_gap','resumed','empty','through_13')}
           for role in 'AB'}
    usage=defaultdict(Counter)
    repeat=defaultdict(Counter)
    scores={}
    for g in b:
        for d,n in g['hist']:
            p=ids(d)
            o=d[1]
            s,k,pk=p['S'],p['K'],p['PK']
            fields=['any',form(p),'held' if d[2]//2 else 'free','seen_cmd' if d[2]%2 else 'new_cmd',
                    'no_predicted_effect' if d[8] else 'tied_max' if d[7]>1 else 'unique_max']
            if k:fields.append('accepted' if pk else 'rejected')
            for key in fields:
                c=usage[key]
                c.update(states=n,latest=n*d[6],raw_change=n*(k!=s),active=n*(pk!=0),
                         earlier_gain=n*(o[k]>o[s]),earlier_loss=n*(o[k]<o[s]),
                         gain_vs_U=n*(o[k]>o[0]),loss_vs_U=n*(o[k]<o[0]),
                         calibrated_change=n*(pk!=p['PS']),calibrated_gain=n*(o[pk]>o[p['PS']]),
                         calibrated_loss=n*(o[pk]<o[p['PS']]))
        for d,streams in g['sampled']:
            p=ids(d)
            for x,y in (('PK','PS'),('K','U'),('PK','U'),('K','S')):
                i,j=p[x],p[y]
                if i==j:continue
                diffs=[change(i,j,d[1],paths,False) for paths in streams]
                z=[int(v>EPS)-int(v< -EPS) for v,_ in diffs]
                key=f'{x}-{y}_opportunity_{d[1][i]-d[1][j]:+}'
                repeat[key].update(n=1,both_positive=int(min(z)>0),both_negative=int(max(z)<0),
                                   both_tie=int(z==[0,0]),opposite=int(min(z)<0 and max(z)>0),
                                   any_cut=int(any(cut for v,cut in diffs)))
    for mode in ['one','three']:
        records=[]
        for g in b:
            check=scene(g,None if mode=='one' else [0,1])['score']
            score=Counter()
            details=defaultdict(Counter)
            items=list(weighted(g,mode))
            assert isclose(fsum(w for _,_,w in items),1.)
            for d,s,w in items:
                p=ids(d)
                def absolute(i):
                    if s is None:return d[1][i]
                    return fsum(a*b for a,b in zip(s[i][1:],(1,.9,.81),strict=True))
                for arm in NAMES:score[arm]+=w*absolute(p[arm])
                for tag in ('K-S','PK-PS','PK-U','K-U','PK-K','PK-F'):
                    x,y=tag.split('-')
                    delta=change(p[x],p[y],d[1],s,False)[0]
                    score[tag]+=w*delta
                    keys=[form(p),'held' if d[2]//2 else 'free',
                          ('accepted' if p['PK'] else 'rejected') if p['K'] else 'no_proposal']
                    for k in keys:details[tag][k]+=w*delta
            for tag,v in details.items():
                assert abs(score[tag]-check[tag])<1.e-10
                assert abs(score[tag]-fsum(v[k] for k in ('same','restored_U','new_override','replaced_override')))<1.e-10
            records.append((g,score,details))
        def subset(keep):
            seq=[s for g,s,z in records if keep(g)]
            return dict(n=len(seq),values={k:mean(s[k] for s in seq) for k in seq[0]} if seq else None)
        # Removing the two-scene batch with the highest fallback count is a sensitivity check only.
        worst=max(s['fallback'] for s in marks.values())
        groups=dict(all=subset(lambda g:True),
                    fresh=subset(lambda g:g['fresh']),
                    zero_fallback_batch=subset(lambda g:marks[g['scene']]['fallback']==0),
                    omit_highest_fallback_batches=subset(lambda g:marks[g['scene']]['fallback']<worst))
        if records:
            for j in range(2,6):groups[f'family_{j}']=subset(lambda g:g['family']==j)
            tags=records[0][2].keys()
            groups['contributions']={tag:{key:mean(z[tag][key] for g,s,z in records)
                   for key in ('same','restored_U','new_override','replaced_override','held','free',
                               'accepted','rejected','no_proposal')} for tag in tags}
        scores[mode]=groups
    return dict(actor=actor,counts=usage,repeated=repeat,values=scores)

if __name__=='__main__':
    base=Path(__file__).resolve().parent/'recorded'
    result=diagnose(*(json.loads((base/(k+'.json')).read_text()) for k in ('summary','coverage')))
    (base/'components.json').write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')
    print(result['values']['three']['all'])
