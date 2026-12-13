"""Secondary paired sensitivity to order and to the two ends of the learning curve."""
from pathlib import Path
from functools import lru_cache
import numpy as np
import sys
import json
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/"phase102"))
from plan102 import mix,rotate,G,N
from material102 import samples,targets
from measure101 import contrast
from tables101 import interval,table


def align(stage):
    path=ROOT/f"phase{stage}"/"recorded"
    rows=(path/"decisions.jsonl").read_text().splitlines()
    y=targets()
    z=np.full((len(rows)//G,G,G,4),np.nan)
    keep=np.full((len(rows)//G,G-1,G),np.nan)
    for j,line in enumerate(rows):
        q,r,items=json.loads(line)
        i=j//G
        if not r:
            subset=samples(y,i)
        for h,d in enumerate(rotate(mix(q),r)):
            truth=np.asarray(y[N:])[subset[d]]
            ok=np.asarray(items[h]["p"])[:,0]==truth
            z[i,h,d]=ok.mean(1)
            if h<G-1:
                end=(np.asarray(items[h]["last"][0])==truth).mean()
                keep[i,h,d]=end-z[i,h,d,-1]
    ref=json.loads((path/"summary.json").read_text())["arms"]["native"]
    assert np.allclose(z.mean((0,2)),ref["curves"])
    assert np.allclose(keep.mean((0,1)),ref["final_minus_first"]["domains"])
    return z,keep


@lru_cache(None)
def indices():
    rng=np.random.default_rng(102107)
    return [rng.integers(0,G,size=(10000,G)) for _ in range(2)]


def crossed(v):
    assert v.shape==(G,G)
    r,d=indices()
    values=v[r[:,:,None],d[:,None,:]].mean((1,2))
    return [v.mean(),*np.sort(values)[[249,9749]]]


def direction(x):
    return str(sum(a>1.e-10 for a in x))+" / "+str(sum(a< -1.e-10 for a in x))


def row(name,v):
    a=contrast(v)
    return [name,interval(a["interval"]),interval(a["by_repeat"]),interval(crossed(v)),
            direction(a["domains"]),direction(a["repeats"])]


def series(q):
    return q[:,7:].mean(1)-q[:,1:4].mean(1)


def panel(phase):
    data,keep=align(phase)
    mean=data[...,1:].mean(3)
    z=mean-data[...,0]
    slopes=np.einsum("rhd,h->rd",z[:,1:],np.arange(-4,5)/60.)
    late=np.einsum("rhd,h->rd",z[:,3:],np.arange(-3,4)/28.)
    early=(z[:,3]-z[:,1])*.5
    values=[("三点平均准确率长减短",series(mean)),
            ("适应收益长减短",series(z)),
            ("8、32 条平均准确率长减短",series(data[...,1:3].mean(-1))),
            ("128 条准确率长减短",series(data[...,-1])),
            ("适应收益斜率，1–9 域",slopes),
            ("适应收益斜率，1–3 域",early),
            ("适应收益斜率，3–9 域",late),
            ("适应收益，长历史减中等历史",z[:,7:].mean(1)-z[:,4:7].mean(1)),
            ("旧域最终减首次学完",keep.mean(1)),
            ("最早学习的旧域，间隔九域",keep[:,0])]
    out=table(["指标","按领域重抽","按重复重抽","交叉重抽","各域正 / 负","重复正 / 负"],
              [row(k,v) for k,v in values])
    out+=["分别考察相邻历史长度下的适应收益变化。",""]
    out+=table(["原历史→多一个领域","按领域重抽","按重复重抽","交叉重抽","各域正 / 负","重复正 / 负"],
              [row(str(t)+"→"+str(t+1),z[:,t+1]-z[:,t]) for t in range(1,9)])
    return out


def main():
    out=["# 是否每多学一个领域都有帮助","",
         "这份补充检查在读取第 107 阶段得分前加入。保留先前的主要判断，并考察均值是否主要受少数位置或某种重抽方式影响。单位为百分点，斜率按每增加一个领域计算。正负计数忽略绝对值小于等于 1e−10 的并列。","",
         "使用两次原生研究的实际代号，分别重建十个抽样轮次乘十个目标领域的配对变化。主分析把相同领域的所有重复保留在一起。按重复重抽则把同一次轮转设计中的全部领域留在一起。两项均重抽 4,000 次。交叉重抽独立重选十个重复和十个领域，再取完整交叉表的均值，重复 10,000 次。三列均为双侧 95% 经验区间。每个领域也可以作为别人的历史，用户跨重复复用，这些检查不能消除所有相关性。","",
         "短、中、长历史依次为已学 1–3、4–6 和 7–9 个领域。早段和后段的斜率共用第三个位置，作为补充描述。差值按未舍入的指标计算，不用单个区间筛选结论。",""]
    for phase,name in [(102,"原受限修订"),(107,"迁移规则和自动选择局部读出")]:
        out+=["## "+name,"",f"[第 {phase} 阶段](../phase{phase}/RESULTS.md)",""]+panel(phase)
    (ROOT/"audit/TASK_SENSITIVITY.md").write_text("\n".join(out))


if __name__=="__main__":
    main()
