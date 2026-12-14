"""Paired blind scoring of one fixed module used with two training objectives."""
import numpy as np
from private import job,output,PUB,OUT,read,oldpos,truths,evalflags,segments,orders
from native_score import decisions,check_split
from fresh import FRESH,OTHER,FINAL


def audit(c,checks):
    x=output(167,c)
    origin=output(156,c)
    previous=output(163,c)
    assert np.array_equal(x['order'],list(orders()))
    assert x['transfer'].shape==(2,64,2,8,3111)
    assert np.array_equal(x['keep'],decisions(x['gain']))
    assert np.array_equal(x['keep'][1],previous['keep'])
    assert (x['counts']==previous['counts']).all() and x['error'].max()<1.e-8
    assert (x['beta']>=0).all() and (x['beta']<=1).all() and not x['beta'][x['counts']==0].any()
    for k in ('post','final'):
        assert np.array_equal(x[k][0,:,:2],origin['small_'+k][:,:2])
        assert np.array_equal(x[k][1],previous[k][:,1:])
    for i in range(2):
        first=np.flatnonzero(x['keep'][i,:,2]&(x['beta'][i].max((1,2))>0))
        ids=sorted({0,*first[:1].tolist()})
        observed=[(r['j'],r['k']) for r in checks if r['c']==c and r['condition']==i]
        assert observed==[(j,k) for j in ids for k in range(8)]
        for v in (x['transfer'][i,:,0],x['transfer'][i,:,1],x['final'][i]):
            no=~x['counts'][i].any(-1)
            assert np.array_equal(v[no,0],v[no,1]) and (v[no,2:]==v[no,2:3]).all()
            for k,selected in enumerate((3,None,6)):
                ok=x['keep'][i,:,k]
                slot=(4,5,7)[k]
                assert np.array_equal(v[~ok,slot],v[~ok,2])
                if selected is not None:
                    assert np.array_equal(v[ok,slot],v[ok,selected])
    return x


def main():
    assert not job(166)['train_gt'] and not job(167)['train_gt']
    for n in (167,168):
        assert job(n-1)['sealed']<read(OUT/str(n)/'budget.json')['start']
    records=job(168)['results']
    assert all(r['rank']==(4 if r['k']<2 else 1) for r in records)
    assert all(r['error']/r['online']<.02 and r['different']/r['full']<.001 for r in records)
    data=[audit(c,records) for c in (0,1)]
    assert check_split(FINAL,(FRESH,OTHER))==(20,640)
    with np.load(OUT/'166'/'base.npz') as orig:
        rr,base=orig['rows'],orig['margin']>0
    new=segments(FINAL)
    old=truths()
    for c,x in enumerate(data):
        out={k:x[k] for k in ('order','counts','beta','scalar','keep','gain','error','info')}
        out.update(arms=np.array(job(167)['arms']),base=evalflags(base,rr,new),
                   transfer=evalflags(x['transfer'],rr,new),post=evalflags(x['post'],oldpos(c),old[c],24),
                   final=evalflags(x['final'],oldpos(c),old[c],24))
        np.savez_compressed(PUB/f'cross{c}.npz',**out)
    print('verified 640 additional dialogues, common deployments, objectives and layouts')


if __name__=='__main__':
    main()
