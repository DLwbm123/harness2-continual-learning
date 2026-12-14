"""Public P3 tables. Only new operations are common between the two cohorts."""
import json
import numpy as np
from compare import PUB,SIZES,summarize,interval,old_stats,run

NAMES=['U24','T24','K24','U48','T48','K48']
PAIRS=['K24-U24','K48-U48','T24-U24','T48-U48','K24-T24','K48-T48','U24-U48','K24-K48']


def main():
    run(fresh=True)
    tables=[]
    details=[]
    for c in range(2):
        with np.load(PUB/f'live{c}.npz',allow_pickle=False) as x:
            assert x['transfer'].shape==(2,8,3,23,24)
            assert x['counts'].shape==(2,8,2)
            assert (x['counts'][0]==x['counts'][1]).all()
            def both(k):
                return np.concatenate(list(x[k]),axis=1)
            table=old_stats(both('post'),both('final'),x['order'])
            table['fresh']=100*both('transfer').mean((0,3))
            tables.append(table)
            active=x['counts']>0
            picked=x['pick'].astype(bool)
            assert not (picked&~active).any()
            assert (x['mapping'][:,:,:6,0]==x['mapping'][:,:,:6,2]).all()
            detail=dict(zero=float(x['base'].mean()*100),zero_old=float((x['old0'].sum(-1)*100/SIZES).mean()),
                        route=x['changes'].mean(1).tolist(),layers=[])
            for i in range(2):
                same=x['mapping'][i,:,-1,0]==x['mapping'][i,:,-1,2]
                assert (same==~picked[i].any(-1)).all()
                for k in ('transfer','final'):
                    assert np.array_equal(x[k][i,same,0],x[k][i,same,2])
                gap=x['diag'][i][active[i]]
                delta=(x['transfer'][i,:,2].astype(float)-x['transfer'][i,:,0])*100
                detail['layers'].append(dict(windows=int(active[i].sum()),chosen=int(picked[i].sum()),
                    changed_paths=int((~same).sum()),lessons=int(x['counts'][i].sum()),
                    linear_disagrees=int(np.sum(gap[:,3]!=picked[i][active[i]])),
                    mean_prediction_mismatch=float(gap[:,1].mean()),
                    accepted_stream_changes=delta[~same].mean((1,2)).tolist(),
                    improved=int((delta>0).sum()),regressed=int((delta<0).sum())))
            details.append(detail)
    out=summarize(NAMES,tables,PAIRS)
    out['details']=details
    for key in ('fresh','endpoint','all7_forget'):
        diff=[z[key][2]-z[key][0]-z[key][5]+z[key][3] for z in tables]
        out[key]['diff']['interaction']=[interval(d) for d in diff]
        if key=='fresh':
            out[key]['diff']['interaction'].append(interval(np.mean(diff,0)))
        print(key,NAMES,np.round(out[key]['average'],4))
    for code,v in out['fresh']['diff'].items():
        print(code,np.round([[t['mean']]+t['ci'] for t in v],3).tolist())
    (PUB/'middle.json').write_text(json.dumps(out,indent=1)+'\n')


if __name__=='__main__':
    main()
