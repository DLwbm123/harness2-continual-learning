"""Sensitivity to task order and operation composition, no training or threshold search."""
import numpy as np
from report import arrays,interval


def details(d,t,a,b):
    return from_arrays(d["order"],arrays(d,t),a,b)


def from_arrays(order,table,a,b):
    delta,old=[x-y for x,y in zip(table[a],table[b])]
    new=delta[:,-1,0]
    cycles=new.reshape(2,4,16,-1).mean((0,2))
    block=old.reshape(2,4,16,-1).mean((0,2))
    # Resample four random rings together with their rotations and both training sets.
    # Retain as a sensitivity only, four blocks are too few for a strong coverage claim.
    rng=np.random.default_rng(210230)
    ring=rng.integers(4,size=(4000,4))
    ops=rng.integers(new.shape[-1],size=(4000,new.shape[-1]))
    resample=cycles[ring[:,:,None],ops[:,None]].mean((1,2))
    src=[new[order[:,0]!=k].mean() for k in range(8)]
    omit=(new.mean(0).sum()-new.mean(0))/(new.shape[-1]-1)
    return dict(cycles=cycles.mean(-1),cycle_old=block[:,0],cycle_source=block[:,1],
                omit_start=[min(src),max(src)],omit_task=[omit.min(),omit.max()],
                cycle_and_operation=np.quantile(resample,[.025,.975]),
                equal_rotations=interval(new.mean(0)),by_group=[v.mean() for v in np.split(new,2)])


def old_differences(d,t,a,b):
    i,j=[d['arms'].index(x) for x in (a,b)]
    order=d['order']
    from report import SIZES
    diff=(d['final'][t,:,i].sum(-1)-d['final'][t,:,j].sum(-1))*100/SIZES
    by_order=np.take_along_axis(diff,order,1)
    return dict(position=by_order.mean(0),by_group=[interval(q.mean(0)) for q in np.split(diff,2)],
                source_groups=[q[:,0].mean() for q in np.split(by_order,2)])
