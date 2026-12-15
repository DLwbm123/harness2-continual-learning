"""Offline paired whole-task evaluation, after all predictions for this split are sealed."""
from pathlib import Path
import sys,json,collections
import numpy as np
import score
R=score.R
def load(jobs,dev,arms,external):
    sizes=[8,8,8] if dev else [50,50,28]
    groups=json.loads((R/('development_order.json'if dev else 'hold_order.json')).read_text())[-3:]
    assert list(map(len,groups))==sizes
    pair=sum(groups[:2],[])
    allkeys=pair+groups[2]
    expected={'O','direct'}
    for k in ['0','1']:
        expected.update(k+'_'+a for a in ['first',*arms])
    for k in external:expected.update((k,'0_'+k+'_first','1_'+k+'_first'))
    by_name={}
    for j in jobs:
        folder=R/str(j)
        assert (folder/'exit1').read_text().strip()=='0'
        seal=json.loads((folder/'complete.json').read_text())
        assert seal['cfg']['dev']==dev
        for k,d in seal['keys'].items():
            assert k in expected and k not in by_name
            slots=pair if k.endswith('_first')else allkeys
            arr=json.loads((folder/(k+'.json')).read_text())
            assert len(arr)==d['n']==len(slots)
            assert set(z['key'] for z in arr)==set(slots)
            for z in arr:
                assert len(z['calls'])==z['turns']==len(z['flags'])
                assert z['memory']==(z['turns'] if any(v in k.split('_') for v in external)else 0)
            by_name[k]={z['key']:z for z in arr}
    assert set(by_name)==expected,(expected-set(by_name),set(by_name)-expected)
    return groups,by_name
def interval(delta):
    x=np.asarray(delta,dtype=float)
    g=np.random.default_rng(245721104)
    return np.percentile(x[g.integers(len(x),size=(10000,len(x)))].mean(1),[2.5,97.5]).tolist()
def evaluate(jobs,dev,arms,external,write_to=None):
    groups,runs=load(jobs,dev,arms,external)
    keys=sum(groups,[])
    # Only now open the answer-holding directory. This is the sole scoring process.
    d,meta=score.readsplit('development'if dev else 'hold')
    assert all(meta['private'][a][1]==meta['private'][b][1] for a,b in zip(groups[0],groups[1],strict=True))
    for k in keys:
        e,y=d[k]
        res=score.check(e,y,[[calls]if calls else []for calls in y])
        if not res['valid']:raise ValueError(('reference replay',keys.index(k),res.get('error_type')))
    memo={}
    def grade(r):
        key=(r['key'],json.dumps([r['calls'],r['flags'],r['issues']],sort_keys=True))
        if key not in memo:memo[key]=score.grade(d,r)
        return memo[key]
    grades={name:{k:grade(r)for k,r in rows.items()} for name,rows in runs.items()}
    public=dict(groups=list(map(len,groups)),development=dev,reference_replay=len(keys),
                unique_checks=len(memo),by_group={},arms={},paired={})
    for name,data in grades.items():
        counts=[]
        for g in groups:
            if g[0]not in data:break
            rows=[data[k]for k in g]
            counts.append(dict(**score.summary(rows),
                        failures=dict(collections.Counter(str(r['first_error'])for r in rows if not r['ok'])),
                        success=[r['ok']for r in rows],strict_success=[r['strict']for r in rows]))
        public['by_group'][name]=counts
    def names(arm,i):
        if arm in ('direct','O'):return arm,arm
        if arm in external:return f'{i}_{arm}_first',arm
        return f'{i}_first',f'{i}_{arm}'
    def array(name,j,field):
        return np.array([grades[name][k][field]for k in groups[j]])
    def read(arm,what='ok'):
        seq=[]
        for i in (0,1):
            snap,end=names(arm,i)
            old=array(snap,i,what)
            finish=array(end,i,what)
            early=array(snap,1-i,what)
            new=array(end,1-i,what)
            extra=array(end,2,what)
            seq.append((old,finish,early,new,extra))
        return [np.stack(v)for v in zip(*seq)]
    def mean(x):return float(np.mean(x)*100)
    def changes(old,new):
        return dict(lost=int(((old==1)&(new==0)).sum()),gained=int(((old==0)&(new==1)).sum()))
    all_arms=['direct','O',*arms,*external]
    for arm in all_arms:
        old,finish,early,new,c=read(arm)
        strict=read(arm,'strict')
        retained=(old-finish).mean(0)*100
        q=dict(ap=mean((finish+new)/2),old_instant=mean(old),old_end=mean(finish),
               forgetting=mean(old-finish),forgetting_ci=interval(retained),last=mean(new),novel=mean(c),
               fwt=mean(early-read('O' if arm not in external+['direct'] else 'direct')[2]),
               strict_ap=mean((strict[1]+strict[3])/2),old_changes=changes(old,finish),
               by_order=[dict(first=mean(old[i]),old=mean(finish[i]),new=mean(new[i]),
                              forgetting=mean(old[i]-finish[i]),ap=mean((finish[i]+new[i])/2),novel=mean(c[i]))for i in (0,1)])
        public['arms'][arm]=q
        print(arm,' '.join(f'{k}={q[k]:.2f}' for k in ('ap','old_instant','old_end','forgetting','last','novel','strict_ap')))
    for k in arms:
        for other in all_arms:
            if k==other:continue
            _,f,_,n,c=read(k)
            _,fo,_,no,co=read(other)
            diff=(f+n-fo-no).mean(0)*50
            scenes=(np.any(f!=fo,axis=0)|np.any(n!=no,axis=0))
            flags=turn_changes=call_diffs=0
            for i in (0,1):
                lhs=names(k,i)[1];rhs=names(other,i)[1]
                for key in groups[0]+groups[1]:
                    a=runs[lhs][key];b=runs[rhs][key]
                    flags+=int(a['flags']!=b['flags'])
                    turn_changes+=sum(x!=y for x,y in zip(a['flags'],b['flags'],strict=True))
                    call_diffs+=int(a['calls']!=b['calls'])
            q=dict(delta=float(diff.mean()),task_ci=interval(diff),old_delta=mean(f-fo),new_delta=mean(n-no),
                   c_delta=mean(c-co),affected_count=int(scenes.sum()),old=changes(fo,f),new=changes(no,n),c=changes(co,c),
                   different_gate_dialogues=flags,different_gate_turns=turn_changes,different_actions=call_diffs)
            public['paired'][k+'-'+other]=q
            if k=='T' and other in ['P','D','O']:print(k,other,q)
    if write_to:
        write_to.parent.mkdir(exist_ok=True,parents=True)
        write_to.write_text(json.dumps(public,indent=2,allow_nan=False)+'\n')
    return public

if __name__=='__main__':
    evaluation=json.loads((Path(__file__).parent/'assessment.json').read_text())
    evaluate(**evaluation,write_to=Path(__file__).parent/'recorded'/'formal.json')
