"""Pure standard-library recomputation. The preregistered unit is the scene."""
import json
from collections import Counter,defaultdict
from statistics import mean
from pathlib import Path

ORDER=['U','E','S','K','PE','PS','PK']
PRIMARY='PK-PS'
CONTRASTS=[('K','S'),('K','U'),('K','E'),('E','U'),('S','U'),('PE','U'),('PS','U'),
           ('PK','PS'),('PK','K'),('PK','U'),('PK','E'),('PK','PE'),('PK','S')]
EPS=1.e-10
def sign(x):return int(x>EPS)-int(x< -EPS)
def avg(xs):
    xs=list(xs)
    return mean(xs) if xs else 0.
def vals(p):
    c,recent,ids,o,v=p
    assert len(ids)==7 and ids[0]==0 and len(o)==len(set(ids))
    return dict(zip(ORDER,ids)),o

def diff(ids,o,paths,x,y,clean):
    a,b=ids[x],ids[y]
    if a==b:return 0.,False
    if paths is None:return o[a]-o[b],False
    l,r=paths[a],paths[b]
    n=min(l[0],r[0])
    if clean and n<3:return 0.,True
    return sum(w*(l[i+1]-r[i+1]) for i,w in enumerate((1.,.9,.81)) if i<n),n<3

def summarize(group,stream=None,clean=False):
    """All branches yielding the same action have exactly the same observed outcome."""
    raw=group['hist'] if stream is None else group['sampled']
    rows=[]
    if stream is None:
        for desc,freq in raw:rows.extend([(desc,None)]*freq)
        assert len(rows)==group['n']
    else:
        rows=[(desc,streams[stream]) for desc,streams in raw]
        assert len(rows)==min(8,group['n'])
    counts=Counter()
    result=defaultdict(list)
    changes=defaultdict(Counter)
    strata=defaultdict(lambda:defaultdict(list))
    for desc,paths in rows:
        ids,o=vals(desc)
        counts['n']+=1
        counts['unique']+=len(o)
        counts['recent']+=desc[1]
        counts['K_U']+=int(ids['K']!=ids['U'])
        counts['K_S']+=int(ids['K']!=ids['S'])
        counts['PK_PS']+=int(ids['PK']!=ids['PS'])
        counts['accepted']+=int(ids['PK']!=ids['U'])
        counts['rejected']+=int(ids['PK']==ids['U']!=ids['K'])
        counts['negative']+=int(desc[-1][-1]<0 and ids['U']!=ids['K'])
        if ids['K']==ids['S']:kind='same'
        elif ids['K']==ids['U']:kind='withdraw'
        elif ids['S']==ids['U']:kind='intervene'
        else:kind='redirect'
        if ids['K']==ids['U']:mode='unchanged'
        elif ids['PK']==ids['K']:mode='adopt'
        else:mode='decline'
        for x,y in CONTRASTS:
            tag=x+'-'+y
            delta,cut=diff(ids,o,paths,x,y,clean)
            result[tag].append(delta)
            changes[tag]['cut']+=int(cut)
            changes[tag][('tie','positive','negative')[sign(delta)]]+=1
            if tag=='K-S':strata[tag][kind].append(delta)
            if tag=='K-U':strata[tag][mode].append(delta)
        for x,cmd in ids.items():
            if paths is None:z=o[cmd]
            else:
                a=paths[cmd]
                z=sum(w*a[i+1] for i,w in enumerate((1.,.9,.81)) if i<a[0])
            result[x].append(z)
    assert counts['accepted']+counts['rejected']==counts['K_U']
    scores={tag:avg(result[tag]) for tag in ORDER+[x+'-'+y for x,y in CONTRASTS]}
    k=counts['K_U']
    scores['PK-random']=scores['PK-U']-counts['accepted']/max(1,k)*scores['K-U']
    # At identical actions the comparison is zero regardless of parsing.
    if counts['accepted'] in (0,k):assert abs(scores['PK-random'])<EPS
    parts={tag:{name:dict(n=len(seq),plus=sum(z>EPS for z in seq),minus=sum(z< -EPS for z in seq),
                          contribution=sum(seq)/max(1,len(rows))) for name,seq in bins.items()}
           for tag,bins in strata.items()}
    return dict(family=group['family'],scene=group['scene'],layout=group['layout'],counts=dict(counts),
                scores=scores,changes=dict(changes),parts=parts)

def pool(groups,streams,clean=False):
    units=[[summarize(g,i,clean) for i in streams] for g in groups]
    active=[u for u in units if u[0]['counts'].get('n',0)>0]
    assert all(all(v['counts']==u[0]['counts'] for v in u) for u in units)
    total=Counter()
    for u in active:total.update(u[0]['counts'])
    tags=units[0][0]['scores']
    cols={}
    for tag in tags:
        per=[avg(v['scores'][tag] for v in u) for u in active]
        scenes=[u[0]['scene'] for u in active]
        out=dict(mean=avg(per),with_empty=sum(per)/len(units),positive_scenes=sum(v>EPS for v in per),
                 per_scene=dict(zip(scenes,per)),per_stream=[avg(u[i]['scores'][tag] for u in active) for i in range(len(streams))])
        for key in ('scene','family','layout'):
            labels=[u[0][key] for u in active]
            out['by_'+key]={k:avg(z for z,h in zip(per,labels) if h==k) for k in sorted(set(labels))}
            out['omit_'+key]={k:avg(z for z,h in zip(per,labels) if h!=k) for k in sorted(set(labels))}
        if '-' in tag and tag!='PK-random':
            out['flips_per_stream']=[dict(sum((Counter(u[i]['changes'][tag]) for u in active),Counter())) for i in range(len(streams))]
        cols[tag]=out
    detail={}
    for tag,keys in [('K-S',['same','withdraw','intervene','redirect']),('K-U',['unchanged','adopt','decline'])]:
        detail[tag]={}
        for k in keys:
            def val(u,i,field):
                return u[i]['parts'].get(tag,{}).get(k,{}).get(field,0)
            detail[tag][k]=dict(n=sum(val(u,0,'n') for u in active),
                positive=[sum(val(u,i,'plus') for u in active) for i in range(len(streams))],
                negative=[sum(val(u,i,'minus') for u in active) for i in range(len(streams))],
                contribution=avg(val(u,i,'contribution') for u in active for i in range(len(streams))))
        assert abs(sum(z['contribution'] for z in detail[tag].values())-cols[tag]['mean'])<EPS
    return dict(scenes=len(active),empty=[u[0]['scene'] for u in units if not u[0]['counts'].get('n',0)],
                counts=dict(total),scores=cols,detail=detail)

def compare(data):
    assert list(data['order'])==ORDER
    gs=data['groups']
    source=[g for g in gs if g['role']=='A']
    audit=[g for g in gs if g['role']=='B']
    assert sorted(g['scene'] for g in source)==list(range(4,24))
    assert sorted(g['scene'] for g in audit)==list(range(16))
    assert not ({g['layout'] for g in source}&{g['layout'] for g in audit})
    one=pool(audit,[None])
    train=pool(source,[None])
    full=pool(audit,[0,1])
    clean=pool(audit,[0,1],True)
    primary=full['scores'][PRIMARY]
    gate={'two_streams':min(primary['per_stream'])>EPS,
          'omit_one':min(primary['omit_scene'].values(),default=0)>EPS,
          'spread':primary['positive_scenes']>=3 and sum(x>EPS for x in primary['by_family'].values())>=2,
          'censor':clean['scores'][PRIMARY]['mean']>EPS,
          'switches':all(full['counts'].get(k,0)>0 for k in ('accepted','rejected','K_S'))}
    for x in ('K','U','E','PE','S','random'):gate['vs_'+x]=full['scores']['PK-'+x]['mean']>EPS
    return dict(pass_all=all(gate.values()),gate=gate,three=full,cut_zero=clean,one=one,source=train)

if __name__=='__main__':
    root=Path(__file__).resolve().parent/'recorded'
    ans=compare(json.loads((root/'summary.json').read_text()))
    (root/'comparison.json').write_text(json.dumps(ans,allow_nan=False,indent=2)+'\n')
    print(ans['gate'])
    print('passed',ans['pass_all'])
