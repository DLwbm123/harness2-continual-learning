"""Matched effects on an untouched common cohort, also under the shifted layout."""
import json
import numpy as np
from compare import PUB,summarize,interval,old_stats

PAIRS=['G-P','G-O','G-Q','G-K','S-P','S-O','G-S','G-F','F-P','T-O','P-O','Q-P','K-P']


def main():
    out={}
    for layout in range(2):
        key=('primary','shift')[layout]
        results={}
        paired=[]
        for cond,name in enumerate(('original','interval')):
            tables=[]
            counts=[]
            for c in range(2):
                with np.load(PUB/f'cross{c}.npz') as x:
                    arms=x['arms'].tolist()
                    assert arms==list('OTPFKQSG')
                    assert x['transfer'].shape==(2,64,2,8,20,32)
                    v=x['transfer'][cond,:,layout]
                    row=old_stats(x['post'][cond],x['final'][cond],x['order']) if not layout else {}
                    row['fresh']=v.mean((0,3))*100
                    tables.append(row)
                    ok=x['keep'][cond,:,2]
                    assert (v[~ok,7]==v[~ok,2]).all() and (v[ok,7]==v[ok,6]).all()
                    diff=v[:,7].astype(int)-v[:,2]
                    counts.append(dict(chosen=int(ok.sum()),up=int((diff>0).sum()),down=int((diff<0).sum()),
                                       eligible=int(x['counts'][cond].any(1).sum()),
                                       frozen=float(x['base'][layout].mean()*100)))
                    if not layout:
                        src=('match','support')[cond]
                        with np.load(PUB/f'{src}{c}.npz') as z:
                            for metric in ('post','final'):
                                if cond:
                                    assert np.array_equal(z[metric][:,1:],x[metric][cond])
                                else:
                                    assert np.array_equal(z[metric][:,11:13],x[metric][cond,:,:2])
            table=summarize(arms,tables,PAIRS)
            table['counts']=counts
            results[name]=table
            paired.append(np.stack([z['fresh'] for z in tables]))
            print(key,name,arms,counts)
            for metric in tables[0]:
                if metric in ('fresh','endpoint','all7_forget'):
                    print(metric,np.round(table[metric]['average'],4))
            for code,stats in table['fresh']['diff'].items():
                if code in ('G-P','G-O','G-Q','S-P','G-S','T-O') and (not layout or code in ('G-P','S-P')):
                    print(code,np.round([[r['mean']]+r['ci'] for r in stats],4).tolist())
        effects=paired[1]-paired[0]
        d=effects[:,7]-effects[:,2]
        results['interaction']=[interval(v) for v in [*d,d.mean(0)]]
        print('interaction',results['interaction'])
        out[key]=results
    cols=['raw_ny','raw_yn','cum_ny','cum_yn','fixed_fp','added_fp','fixed_fn','added_fn',
          'dialogue_up','dialogue_down','positions']
    with np.load(PUB/'switches.npz') as z:
        out['switches']={}
        for split in ('new','old'):
            v=z[split].sum((0,2))
            assert np.array_equal(v[:,2],v[:,5]+v[:,6])
            assert np.array_equal(v[:,3],v[:,4]+v[:,7])
            out['switches'][split]={name:dict(zip(cols,row.tolist())) for name,row in
                                    zip(('original','interval'),v)}
    print(out['switches'])
    (PUB/'cross.json').write_text(json.dumps(out,indent=1)+'\n')


if __name__=='__main__':
    main()
