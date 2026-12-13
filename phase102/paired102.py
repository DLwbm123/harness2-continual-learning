"""Descriptive paired paths. Same problem and same support items in each history comparison."""
from plan102 import HERE,N,G,SEEDS,mix,rotate
from material102 import samples,targets
from measure101 import contrast
from tables101 import table,interval,DOMAINS
import json
import numpy as np

def first_stable(correct):
    # The first checkpoint from which all remaining checkpoints are right.
    # Index four denotes still censored after 128 observations.
    return 4-np.logical_and.accumulate(correct[:,::-1,:],axis=1).sum(axis=1)


def build(path=HERE, seeds=SEEDS):
    records=iter(json.loads(q) for q in (path/"recorded/decisions.jsonl").read_text().splitlines())
    y=targets()
    truth=np.asarray(y[N:])
    series=[]
    for rep,s in enumerate(seeds):
        dev=samples(y,rep)
        curr={}
        for r in range(G):
            ss,rr,rows=next(records)
            assert (s,r)==(ss,rr)
            for h,d in enumerate(rotate(mix(s),r)):
                pred=np.asarray(rows[h]["p"])[:,0]
                ids=dev[d]
                curr[h,d]=pred==truth[ids]
        series.append([[curr[h,d] for h in range(G)] for d in range(G)])
    assert next(records,None) is None
    z=np.asarray(series)
    assert z.shape[:4]==(len(seeds),G,G,4)
    a,b=z[:,:,1:4],z[:,:,7:]
    wins=(~a & b).sum(axis=(0,1,2,4))
    lost=(a & ~b).sum(axis=(0,1,2,4))
    early=first_stable(a.reshape(-1,4,z.shape[-1])).reshape(*a.shape[:3],-1)
    late=first_stable(b.reshape(-1,4,z.shape[-1])).reshape(*b.shape[:3],-1)
    net=(late<early).astype(float)-(late>early).astype(float)
    e=contrast(net.mean((2,3)))
    lines=["# 同一条请求需要多少反馈才开始持续答对","","这是追加的描述性分析，不能替代预先规定的学习曲线判断。对同一目标、同一顺序种子、同一条验证请求，分别配对 1 与 7、2 与 8、3 与 9 个历史领域。配对内新任务的训练请求、次序和弱反馈相同。记录为实际执行的代号。不同历史的查阅位置可以不同。",""]
    lines+=table(["反馈条数","两边都对","仅长历史对","仅短历史对","两边都错"],
                 [[k,int((a & b).sum((0,1,2,4))[j]),int(wins[j]),int(lost[j]),
                      int((~a & ~b).sum((0,1,2,4))[j])] for j,k in enumerate([0,8,32,128])])
    lines+=["持续答对取 0、8、32、128 中最早一个从该时点到末次测量都正确的点。最后仍错记为未达。未达在比较中排在 128 之后，两边未达计同档。探针数按配对计，重复测量保留在各领域中。",""]
    labels=["0","8","32","128","未达"]
    lines+=table(["短历史 ∖ 长历史",*labels],[[labels[i],*[int(((early==i)&(late==j)).sum()) for j in range(5)]] for i in range(5)])
    lines+=["长历史提前 "+str(int((late<early).sum()))+" 次，延后 "+str(int((late>early).sum()))+
            " 次，同档 "+str(int((late==early).sum()))+" 次。提前率减延后率为 "+interval(e["interval"])+" 个百分点。此处持续指实测时点，不推断两个反馈量之间的情况。",""]
    lines+=table(["领域","长历史提前","长历史延后","同档"],[[d,int((net[:,i]>0).sum()),int((net[:,i]<0).sum()),int((net[:,i]==0).sum())] for i,d in enumerate(DOMAINS)])
    (path/"PAIRS.md").write_text("\n".join(lines))


if __name__=="__main__":
    build()
