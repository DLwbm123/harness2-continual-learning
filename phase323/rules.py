"""Outcome-free choice of commands and the rule for a single paired teaching example."""
from collections import Counter
from random import Random

ARMS=('0','1','2','3')
NAMES={'0':'R','1':'M','2':'F','3':'G','4':'B'}
STREAMS=(3128800,3129800)

def draw(rows,j):
    selected=[]
    for q in range(2):
        indices=[i for i,r in enumerate(rows) if r['scene']==4*j+q]
        assert len(indices)==sum(rows[i]['idx']==k for k,i in enumerate(indices))
        ids=Random(3234100+2*j+q).sample(indices,min(16,len(indices)))
        selected.extend(sorted(ids))
    assert 0<=len(selected)<=32 and len(set(selected))==len(selected)
    return selected

def decision(arm,rec):
    assert arm in ARMS
    p=rec['policy']
    assert p['U']==0
    revert=arm in ('1','3') and p['K']==0 and p['S']!=0
    key='S' if arm=='2' or revert else 'K'
    a=p[key]
    if not a:return dict(reason='same')
    v=rec['verdict'][key]
    d=rec['o'][a]-rec['o'][0]
    assert d in (-1,0,1) and v in (-1,0,1)
    if arm=='0':reason='control'
    elif d==0:reason='tie'
    elif arm=='3':reason='taught'
    elif revert and d>0:reason='reversion_refuted'
    elif not v:reason='unsure'
    elif d!=v:reason='conflict'
    else:reason='taught'
    return dict(reason=reason,prior=v,d=d,proposed=a,withdraw=int(revert))

def summarize(arm,rows):
    z=Counter()
    for r in rows:
        out=decision(arm,r)
        z.update(states=1)
        z[out['reason']]+=1
        if decision('3',r)['reason']=='taught':z['ungated']+=1
        if 'prior' not in out:continue
        z['eligible']+=1
        z['withdrawal_cases']+=out['withdraw']
        z[{-1:'negative',0:'undetermined',1:'positive'}[out['prior']]]+=1
        z['opportunity_ties']+=int(out['d']==0)
        if out['reason']=='taught':
            z['teach_advice' if out['d']==1 else 'teach_original']+=1
            z['withdrawals']+=int(out['withdraw'] and out['d']==-1)
            z['unretracted_alternative']+=int(out['withdraw'] and out['d']==1)
    assert z['taught']==z['teach_advice']+z['teach_original']
    assert z['states']==len(rows)
    return dict(z)

def schedule(slot):
    """First two stages are assessed on the same eight old items. Cross devices on stream two."""
    assert slot in ('5','7')
    jobs=[]
    for h,stream in enumerate(STREAMS):
        side='57'.index(slot)^h
        if side==0:jobs.append(('4',0,stream))
        for at in (6,2):
            for arm in (('0','3') if side==0 else ('1','2')):
                jobs.append((arm,at,stream))
    return jobs

def label(arm,at,stream):
    return f'{arm}.{at}.{stream}'

def order():
    return [(j,q) for k in (0,2,4) for q in range(4) for j in (k,k+1)]
