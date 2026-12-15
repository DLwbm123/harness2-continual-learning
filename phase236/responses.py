"""Measure the size of the intervention, including changes hidden by a near-zero mean."""
from aggregate import IDS,REC,phase,json,np


def analyze(blocks):
    result=[]
    for t in range(2):
        by_step=[]
        x=np.concatenate([z['checks'][t][z['counts'][t,:,0]>0] for z in blocks])
        mask=np.concatenate([z['counts'][t,:,0]>0 for z in blocks])
        assert len(x)==3*58
        for h in (0,1):
            d=x[:,h,0]
            union=d[:,1]+d[:,2]-d[:,3]
            assert np.allclose(d[:,13],union-d[:,3])
            assert np.allclose(d[:,5],np.round(d[:,5]))
            by_step.append(dict(enter=int(d[:,1].sum()),exit=int(d[:,2].sum()),
                    shared=int(d[:,3].sum()),different=int(d[:,13].sum()),
                    eligible=int(d[:,0].sum()),intersection_union=d[:,3].sum()/union.sum(),
                    same=int((d[:,13]==0).sum()),early_equal=int((d[:,1]==d[:,3]).sum()),
                    late_equal=int((d[:,2]==d[:,3]).sum()),
                    median_relative_step=np.median(d[:,8]),
                    inactive=int((d[:,8]==0).sum()),
                    start_end_norm=(d[:,7]/np.maximum(d[:,6],1.e-24)).mean(),
                    norm_retained_cumulative=(x[:,h,0,7]/np.maximum(x[:,0,0,6],1.e-24)).mean(),
                    after_response=(d[:,15]/np.maximum(d[:,14],1.e-24)).mean(),
                    largest_linear_error=d[:,10].max()))
        arms=blocks[0]['arms']
        pairs={}
        def lookup(name):
            j=arms.index(name)
            return np.concatenate([np.concatenate([d['pretransfer'][t,:,:,j,0],
                       d['transfer'][t,:,None,j,0]],1) for d in blocks])
        for k in ('UT-P','AT-P','T-P','D-P','D-UT','D-B','D-I','D-L','D-R','D-S','B-C',
                  'C-UT','D-D7','D7-B','D-D8','D8-B','HD-T','AD-AT'):
            a,b=map(lookup,k.split('-'))
            g=a&~b
            h=b&~a
            take=mask if k not in ('AT-P','AD-AT') else np.ones_like(mask)
            g,h=g[take],h[take]
            n=len(mask)*13*48
            corrected=100*g.sum((0,2,3))/n
            lost=100*h.sum((0,2,3))/n
            assert np.allclose(corrected-lost,(a.mean((0,2,3))-b.mean((0,2,3)))*100)
            pairs[k]=dict(gain=corrected,loss=lost,net=corrected-lost,affected=(g|h).any((2,3)).sum(0),
                          possible=int(take.sum()))
        result.append(dict(conflicts=by_step,change=pairs))
    return result


if __name__=='__main__':
    result=analyze([phase(n,REC) for n in IDS])
    (REC/'responses.json').write_text(json.dumps(result,default=lambda x:x.tolist(),allow_nan=False,
                                                 separators=(',',':'))+'\n')
    for t,o in enumerate(result):
        print(t,[(round(q['intersection_union'],4),q['same'],round(q['norm_retained_cumulative'],4)) for q in o['conflicts']])
        for key in ('D-B','D-I','D-L','B-C','D-D7','D7-B'):
            x=o['change'][key]
            print(key,x['affected'],np.round([x['gain'][-1],x['loss'][-1],x['net'][-1]],4))
