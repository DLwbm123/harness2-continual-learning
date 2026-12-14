"""Prespecified ranking, sign checks, delayed eligibility and matched random controls."""
import numpy as np
from schedule import values

ARMS=("base","direct","lagged_raw","rank_raw","lagged_safe","rank_safe","joint",
      "only_R","only_P","draw0","draw1","row_rank")
SHADOW=("raw","safe","row")
JOINT=ARMS.index("joint")


def choose(score,allow=None):
    keep=np.ones(8,dtype=bool) if allow is None else allow
    m=np.zeros(8,dtype=bool)
    ids=np.flatnonzero(keep)
    m[ids[np.argsort(-score[ids],kind="stable")[:2]]]=True
    return m


def decisions(old,change,group,order_index):
    # Source s has s+1 old tasks, and three completed downstream tasks.
    assert old.shape==(4,3,4,8) and change.shape==(4,3,2,3,8)
    chosen=np.zeros((len(ARMS),4,8),dtype=bool)
    scores=np.zeros((4,3,3,8))
    for s in range(4):
        for k in range(3):
            v=values(old[s,k,:s+1],change[s,k])
            scores[s,k]=np.stack([v["retention"],v["plasticity"],v["joint"]])
        r,p,rank=scores[s,1]
        eligible=(r>=0.)&(p>1.e-8)
        chosen[1,s]=chosen[2,s]=chosen[4,s]=True
        chosen[3,s]=choose(scores[s,0,2])
        chosen[5,s]=choose(rank)
        chosen[JOINT,s]=choose(rank,eligible)
        chosen[7,s]=choose(r,r>0)
        chosen[8,s]=choose(p,p>1.e-8)
        n=chosen[JOINT,s].sum()
        for j in range(2):
            rng=np.random.default_rng([13100,group,order_index,s,j])
            chosen[9+j,s,rng.permutation(8)[:n]]=True
        chosen[11,s]=choose(scores[s,2,2])
    return chosen,scores


def summaries(archive,masks,t):
    # Only the unchanged direct-teaching control can access more recent archives.
    out=np.zeros((len(ARMS),2,16))
    if t:
        out[1]=archive[:t,0].sum((0,1))
    if t>=4:
        n=t-3
        assert n<=4
        for k in range(2,len(ARMS)):
            out[k]=archive[:n,int(k>=4)][masks[k,:n]].sum(0)
    return out
