"""Expected effect in the fixed 58-opportunity, one-pair allocation diagnosis."""
import numpy as np
from aggregate import phase,arrays,IDS,REC,pooled,summary,short,primary_rule,json
from coverage import breakdown


def schedule(order,flag,within=True):
    p=np.zeros(len(order))
    info=[]
    for group in range(2):
        in_group=np.arange(len(order))//64==group
        for j in (range(8) if within else [None]):
            use=in_group if j is None else in_group&(order[:,0]==j)
            assert int(use.sum())==(64 if j is None else 8)
            p[use]=flag[use].mean()
            info.append(int(flag[use].sum()))
            assert np.isclose(p[use].sum(),flag[use].sum())
    assert np.isclose(flag.sum(),58) and np.isclose(p.sum(),58)
    return p,info


def apply(scores,prob):
    # Contributions to the mean, not additional states, labels or trajectories.
    return tuple((a-b)*prob.reshape((len(a),)+(1,)*(a.ndim-1)) for a,b in zip(scores['AT'],scores['P']))


def summarize(scores,flag,p):
    out={'active':apply(scores,flag),'random':apply(scores,p),'gap':apply(scores,flag-p)}
    result={k:summary(out,[(k,1)]) for k in out}
    for i in range(2):
        assert np.allclose(out['gap'][i],out['active'][i]-out['random'][i])
    return result


def calculate():
    blocks=[phase(i,REC) for i in IDS]
    result=dict(coverage=breakdown(blocks),settings=[])
    for t in (0,1):
        a=blocks[0]['counts'][t,:,0]>0
        assert all(np.array_equal(a,b['counts'][t,:,0]>0) for b in blocks)
        table=[arrays(d,t) for d in blocks]
        scores=pooled(table)
        out={}
        for name,within in [('conditional',True),('group',False)]:
            p,budget=schedule(blocks[0]['order'],a,within)
            info=summarize(scores,a,p)
            info['budget']=budget
            info['by_seed']=[short(summarize(s,a,p)['gap']) for s in table]
            info['passed']=primary_rule(info['gap'])
            out[name]=info
        result['settings'].append(out)
    result['supported']=all(all(q['conditional']['passed']) for q in result['settings'])
    return result


if __name__=='__main__':
    d=calculate()
    (REC/'allocation.json').write_text(json.dumps(d,default=lambda x:x.tolist(),separators=(',',':'),
                                                   allow_nan=False)+'\n')
    for t,x in enumerate(d['settings']):
        for name,u in x.items():
            print(t,name,u['budget'],u['passed'])
            print('selected/random/gap',np.round([u[k]['new']['mean'] for k in ('active','random','gap')],5))
            print('paired',short(u['gap']))
