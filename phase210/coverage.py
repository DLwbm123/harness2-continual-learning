"""Descriptive decomposition of the fixed AT vs UT contrast, with no new candidate or threshold."""
from report import phase,combine,arrays,save
from confirmation_report import TRIALS,pooled,compare
import numpy as np


def breakdown(blocks,keys=('AT-P','UT-P','AT-UT')):
    out=[]
    for t in (0,1):
        mask=blocks[0]['counts'][t,:,0]>0
        assert mask.sum()==58
        scores=pooled([arrays(b,t) for b in blocks])
        result={}
        for k in keys:
            stats=[compare(scores,k,q) for q in (mask,~mask)]
            full=compare(scores,k)
            for field in (lambda v:v['new']['mean'],lambda v:v['old_vector'][0]):
                assert np.isclose(sum(field(q)*q['n']/128 for q in stats),field(full))
            result[k]=stats
            print(t,k,np.round([[q['n'],q['new']['mean'],*q['new']['ci'],q['old_vector'][0],
                                q['n']*q['new']['mean']/128] for q in stats],4).tolist())
        out.append(result)
    return out


if __name__=='__main__':
    save('coverage.json',breakdown([combine(pair) for pair in TRIALS]))
