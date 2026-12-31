"""Post hoc attribution. Prefix visits and first divergences do not identify a causal effect."""
from collections import Counter,defaultdict
from statistics import mean
from pathlib import Path
import json

def summary(z):
    train=z['calibration']['meta']
    ev=z['proof'];ch=ev['choice'];use=ch['use'];diff=ch['differences']
    result={}
    for name in ('all','logged','reversed','empty','carrying','later','old_only','early_commit'):
        def accept(i):
            return {'all':True,'logged':diff[i]>0,'reversed':diff[i]<0,'empty':train[i]['stage']==0,
              'carrying':train[i]['stage']==1,'later':train[i]['stage']>=2,
              'old_only':all('G'not in origins for origins in train[i]['origins']),
              'early_commit':len(set(train[i]['matched']))==1 and train[i]['matched'][0]>=0}[name]
        ids=set(i for i in use if accept(i))
        if not ids:continue
        x=result[name]=dict(n=len(ids),prior=sum(ev['check'][i]for i in ids),
                current=sum(ev['check'][i]*(1 if diff[i]>0 else -1)for i in ids),free={},fit={})
        for k,f in z.get('free',{}).items():
            h=Counter()
            for obs in f['data']:
                i=obs['idx']
                if i not in ids:continue
                j=obs['pick'];u=int(diff[i]<0)
                h['invalid'if j==-2 else 'other'if j==-1 else 'up'if j==u else 'down']+=1
            assert sum(h.values())==2*len(ids)
            x['free'][k]={s:h[s]for s in ('up','down','other','invalid')}
        for k,b in z.get('fit',{}).items():
            eff=[a for a in b['effects']if a['idx']in ids]
            assert len(eff)==2*len(ids)
            margins=[t['positive']-t['negative']for t in eff]
            x['fit'][k]=dict(up=mean(t['positive']for t in eff),down=mean(t['negative']for t in eff),
                            margin=mean(margins),widen=sum(v>0 for v in margins))
    return result

def reach():
    from io328 import read,out
    from chain import row
    from measure import ARMS
    assert Path('guard.exit').read_text().strip()=='0'
    z=read(out('report'));ev=z['proof'];chosen=ev['choice']
    sample={x['idx']:x for x in read('examples.json')if x['idx']in chosen['use']}
    ids={(s['q'],tuple(t['act']for t in s['prefix'])):i for i,s in sample.items()}
    assert len(ids)==len(sample)==len(chosen['use'])
    def matches(i,a):
        if i is None:return 'missing'
        cmds=sample[i]['choices'];expected=int(chosen['differences'][i]<0)
        return 'up'if a==cmds[expected]else 'down'if a==cmds[1-expected]else 'other'
    def walk(ep):
        p=[];visits=[];hits=[];q=ep['q']
        for s in ep['steps']:
            i=ids.get((q,tuple(p)))
            if i is not None:
                assert ep['goal']==sample[i]['goal']and s['menu']==sample[i]['menu']
                visits.append(i);hits.append(matches(i,s['act'])if s['valid']else'invalid')
            if not s['valid']:break
            p.append(s['act'])
        return visits,hits
    tables={};eps={};flips={}
    for k in ARMS:
        episodes=read(out('new'+k))
        eps[k]={(e['q'],e['rep']):e for e in episodes}
        n=Counter();unique=set();individual=Counter()
        for ep in episodes:
            vs,picks=walk(ep)
            unique.update(vs);individual.update(vs)
            n.update(picks)
            n.update(dict(reached=int(bool(vs)),total=len(vs),visited_success=int(bool(vs)and row(ep)['clean'])))
        tables[k]=dict(n={u:n[u]for u in ('reached','total','up','down','other','invalid','visited_success')},unique=len(unique),
                  counts=[[i,individual[i]]for i in sorted(sample)])
    base=eps['G4']
    for k in ('C','D','P'):
        cases=Counter();arr=defaultdict(Counter)
        for key,r in base.items():
            v=eps[k][key];p=[];result='same';treatment='none';control='none'
            for x,y in zip(r['steps'],v['steps']):
                if not x['valid']or not y['valid']:
                    result='censored'
                    break
                if x['act']!=y['act']:
                    idx=ids.get((key[0],tuple(p)))
                    if idx is not None:
                        assert x['menu']==y['menu']==sample[idx]['menu']
                        treatment=matches(idx,y['act']);control=matches(idx,x['act'])
                        result='selected'
                    else:result='outside'
                    break
                p.append(x['act'])
            if result=='same':assert len(r['steps'])==len(v['steps'])
            a=row(v)['clean'];b=row(r)['clean']
            arr[result].update(dict(n=1,win=int(a>b),loss=int(a<b),net=a-b))
            if result=='selected':cases[control+'_'+treatment]+=1
        assert sum(v['n']for v in arr.values())==72
        assert sum(v['net']for v in arr.values())==z['paired']['E'][k+'_G4']['delta']
        flips[k]=dict(change=dict(arr),commands=dict(cases))
    return dict(visits=tables,divergence=flips,groups=summary(z))
if __name__=='__main__':
    d=Path(__file__).resolve().parent/'recorded'
    result=json.loads((d/'summary.json').read_text())
    check=json.loads((d/'attribution.json').read_text())
    assert summary(result)==check['groups']
    print(check['divergence'])
