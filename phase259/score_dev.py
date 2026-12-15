"""After all submissions have finished, grade only the 16 known dev scenarios."""
import sys,json
from pathlib import Path
from collections import Counter
import numpy as np
ROOT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT.parent/'phase245'))
import score
from checks import runtime
from retention import transitions

DIR=ROOT.parent/'runs/phase259'
EXPECTED={'direct','P','RC'} | {f'{j}_{a}' for j in range(2) for a in ['first','M','T','S']}


def load(job):
    folder=DIR/str(job)
    assert (folder/'exit1').read_text().strip()=='0'
    seal=json.loads((folder/'complete.json').read_text())
    assert seal['cfg']['evaluate'] and set(seal['keys'])==EXPECTED
    flow=json.loads((score.R/'development_order.json').read_text())
    groups=[flow[0]+flow[2],flow[1]+flow[3]]
    assert list(map(len,groups))==[16,16]
    runs={}
    for name,rec in seal['keys'].items():
        rows=json.loads((folder/(name+'.json')).read_text())
        assert rec['n']==len(rows)==32
        assert {r['key'] for r in rows}==set(sum(groups,[]))
        for r in rows:
            assert r['turns']==len(r['flags'])==len(r['calls']) and all(r['flags'])
            assert r['memory']==(r['turns'] if name=='RC' else 0)
        runs[name]={r['key']:r for r in rows}
    return groups,runs


def first_difference(a,b):
    for ca,cb in zip(a['calls'],b['calls'],strict=True):
        if ca==cb:
            continue
        if not ca or not cb:
            return 'made_or_skipped'
        x,y=[[score.literal(v)[0] for step in c for v in step] for c in (ca,cb)]
        return 'tool_sequence' if x!=y else 'same_names'
    return 'same'


def interval(d):
    r=np.random.default_rng(259721104)
    return np.percentile(d[r.integers(len(d),size=(10000,len(d)))].mean(axis=1),
                         [2.5,97.5]).tolist()


def calculate(groups,runs):
    records,meta=score.readsplit('development')
    for a,b in zip(*groups,strict=True):
        assert meta['private'][a][1]==meta['private'][b][1]
    for key in sum(groups,[]):
        e,y=records[key]
        assert score.check(e,y,[[t] if t else [] for t in y])['valid']
    result=dict(development=True,scenarios=16,replayed=32,by_group={},summary={},pairs={})
    memo={}
    for name,paths in runs.items():
        row=[]
        for group in groups:
            batch=[]
            for key in group:
                p=paths[key]
                k=key,json.dumps([p['calls'],p['issues']],sort_keys=True)
                if k not in memo:
                    memo[k]=score.grade(records,p)
                batch.append(memo[k])
            row.append(dict(**score.summary(batch),
                success=[m['ok'] for m in batch],strict_success=[m['strict'] for m in batch],
                failures=dict(Counter(m['first_error'] for m in batch if not m['ok']))))
        result['by_group'][name]=row

    def target(method,j):
        if method=='last_only':
            return f'{1-j}_first'
        if method in ('direct','P','RC'):
            return method
        return f'{j}_{method}'

    def read(method,field='success'):
        return np.array([[v[field] for v in result['by_group'][target(method,j)]] for j in (0,1)])

    def pct(values):
        return float(values.mean()*100)

    initial=read('first')
    old0=np.stack([initial[j,j] for j in (0,1)])
    new0=np.stack([initial[j,1-j] for j in (0,1)])
    names=['direct','first','last_only','P','M','S','T','RC']
    def switched(a,b):
        return transitions(a.ravel(),b.ravel())

    for method in names:
        y=read(method)
        old=np.stack([y[j,j] for j in (0,1)])
        new=np.stack([y[j,1-j] for j in (0,1)])
        info=dict(ap=pct(y),strict_ap=pct(read(method,'strict_success')),
                  pilot=pct(y[:,:,:8]),check=pct(y[:,:,8:]),orders=[pct(v) for v in y])
        if method not in ('direct','RC'):
            info.update(instant=pct(old0),old=pct(old),new=pct(new),forget=pct(old0-old),
                        retention=switched(old0,old),plasticity=switched(new0,new),
                        old_orders=[pct(v) for v in old], new_orders=[pct(v) for v in new])
        result['summary'][method]=info
    for method in names:
        for baseline in ('direct','P','S'):
            if method==baseline:
                continue
            a,b=read(method),read(baseline)
            delta=(a-b).mean(axis=(0,1))*100
            actions=Counter()
            for j in (0,1):
                x,y=target(method,j),target(baseline,j)
                for key in sum(groups,[]):
                    actions[first_difference(runs[x][key],runs[y][key])]+=1
            result['pairs'][method+'-'+baseline]=dict(delta=float(delta.mean()),
                strict=pct(read(method,'strict_success')-read(baseline,'strict_success')),
                ci=interval(delta), outcomes=switched(b,a),first_difference=dict(actions))
    result['unique_grades']=len(memo)
    s=result['summary']
    result['advance']=bool(s['T']['ap']>max(s[k]['ap'] for k in ('direct','P','S')) and
                           s['T']['old']>=s['P']['old'] and s['T']['strict_ap']>=s['direct']['strict_ap'])
    return result


def main():
    plan=json.loads((ROOT/'runs.json').read_text())
    jobs=[int(n) for n,cfg in plan.items() if cfg['evaluate']]
    assert len(jobs)==1
    groups,runs=load(jobs[0])
    result=calculate(groups,runs)
    out=ROOT/'recorded'
    out.mkdir(exist_ok=True)
    stats=[]
    for n in plan:
        if plan[n].get('failed'):
            continue
        job=runtime(DIR,int(n))
        job.update(json.loads((DIR/n/'complete.json').read_text()))
        stats.append(job)
    (out/'summary.json').write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')
    (out/'run_stats.json').write_text(json.dumps(stats,indent=2,allow_nan=False)+'\n')
    for name,row in result['summary'].items():
        print(name,row['ap'],row['strict_ap'],row.get('old'),row.get('new'),row.get('forget'))
    print('advance',result['advance'])
    for ref in ('direct','P','S'):
        print(ref,result['pairs']['T-'+ref])

if __name__=='__main__':
    main()
