"""Post-hoc shortlist diagnostics, with both sets of actual quotas held fixed."""
import json
from collections import Counter,defaultdict
from pathlib import Path
import random
import sys
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(1,str(ROOT/"phase94"))
from plan94 import GROUPS,world,stream,ARMS
from tables94 import TITLES,table,pct

NAMES=dict(both="即时加延迟",current="仅即时",shift="错配",low="最低分差")


def rows(i,seeds):
    with (ROOT/f"phase{i}"/"recorded"/"decisions.jsonl").open() as f:
        for line in f:
            item=json.loads(line)
            if item[0] in seeds:
                yield item


def order(seed,t,batch,priority):
    rank=sorted(range(len(batch)),key=lambda i:batch[i][2])
    n=len(rank)
    edges=[0,n//10,n//5,2*n//5,n]
    cells=[rank[a:b] for a,b in zip(edges,edges[1:])]
    group=[None]*n
    for g,cell in enumerate(cells):
        for i in cell:
            group[i]=g
    actual={i for i,v in enumerate(batch) if v[1] is not None}
    quota=[sum(i in actual for i in cell) for cell in cells]
    stable=[sorted(cell,key=priority.__getitem__) for cell in cells]
    for g,cell in enumerate(cells):
        random.Random(1000*seed+10*t+g).shuffle(cell)
    def allocate(q,version=cells):
        return {i for g in GROUPS for i in version[g][:q[g]]}
    assert allocate(quota)==actual and len(actual)==n//5
    return dict(groups=group,selection=actual,quota=quota,with_quota=allocate,
                stable=allocate(quota,stable))


def compare(seed,t,ids,a,b):
    n=len(ids)
    # Same random permutation for the same arriving requests in the paired runs.
    perm=sorted(range(n),key=ids.__getitem__)
    random.Random(1000000+10*seed+t).shuffle(perm)
    priority={i:j for j,i in enumerate(perm)}
    left=order(seed,t,a,priority)
    right=order(seed,t,b,priority)
    x,y=left["selection"],right["selection"]
    def distance(u,v):
        assert len(u)==len(v)
        return len(u-v)
    q=distance(x,left["with_quota"](right["quota"]))
    assert q==distance(y,right["with_quota"](left["quota"]))
    return Counter(n=n,capacity=len(x),short=sum(v[0]!=w[0] for v,w in zip(a,b,strict=True)),
                   group=sum(g!=h for g,h in zip(left["groups"],right["groups"],strict=True)),
                   moved=distance(x,y),quota=q,
                   rank_left=distance(x,right["with_quota"](left["quota"])),
                   rank_right=distance(y,left["with_quota"](right["quota"])),
                   stable=distance(left["stable"],right["stable"]))


def main():
    report=json.loads((ROOT/"phase95"/"recorded"/"summary.json").read_text())
    seeds=report["cost"]["seeds"]
    a,b=(rows(i,seeds) for i in (94,95))
    result=defaultdict(Counter)
    for seed in seeds:
        for t,ids in enumerate(stream(seed)):
            cached=[next(a) for _ in ids]
            actual=[next(b) for _ in ids]
            assert all(x[:3]==y[:3]==[seed,t,i] for i,x,y in zip(ids,cached,actual,strict=True))
            if not t:
                continue
            for k,name in enumerate(ARMS[:4]):
                d=compare(seed,t,ids,[r[3+k] for r in cached],[r[3+k] for r in actual])
                result[world(seed),name,0].update(d)
                result[world(seed),name,t].update(d)
    assert next(a,None) is None and next(b,None) is None
    lines=["# 同一条请求为什么有时被查，有时没有","",
           "在[缓存](../phase94/RESULTS.md)和[实际推理](../phase95/RESULTS.md)两次独立运行中，逐批对齐相同的用户、顺序和表。下面所有数值都只检验查阅名单，未重跑模型，也不评价换一种抽样方法后的正确率。","",
           "每次选择由短分差排序和四组的名额共同决定。先按分差排名，截出四组，再以相同种子打乱各组的排名位置。一个人只要在同组内的排名发生变化，就可能得到不同的随机顺位。下次的分差、名额和训练材料都会受到之前差异的影响。","",
           "先复原两条路径的实际查阅，再做三种当批替换。","",
           "1. 固定一侧的分差和排序，只换四组名额。这一项与固定哪一侧无关。",
           "2. 固定四组名额，只换短分差。分别固定两套名额，再平均两次名单变动数。",
           "3. 两侧都保留本来的组别和各组名额，但为同一到达者分配相同的随机优先次序，打乱之前先按问题行号对齐。两边同一条请求的组内排名变化不再单独改变抽签次序。","",
           "前三列比例按问题数或查询名额分别计。后三列均为要替换的名额占查询总量的百分比。各次替换会相互抵消或放大，不能相加为总变动。",""]
    def row(name,d):
        den=d["capacity"]
        return [name,pct(d["short"],d["n"]),pct(d["group"],d["n"]),pct(d["moved"],den),
                pct(d["quota"],den),pct((d["rank_left"]+d["rank_right"])/2,den),pct(d["stable"],den)]
    for w in ("bank","moving"):
        lines+=["## "+TITLES[w],"",
                "各方法合并第 1–6 批和两个顺序。前三种控制器组内随机挑选。最低分差整组取前 20%，组内顺序不影响名单。",""]
        for name in ARMS[:4]:
            q=result[w,name,0]
            target=report["worlds"][w]["agreement"][name]
            assert q["capacity"]==target["queries"] and q["moved"]==q["capacity"]-target["intersection"]
        header=["方法或批号","短代号不同","分组不同","实际换人","只换名额","只换分差","按人对齐再抽"]
        lines+=table(header,[row(NAMES[name],result[w,name,0]) for name in ARMS[:4]])
        lines+=["主方法逐批展开。第 1 批两边累计的即时和延迟收益都为空，名额完全相同，可以单独看排序差异。",""]
        lines+=table(header,[row(t,result[w,"both",t]) for t in range(1,7)])
    lines+=["真实和缓存运行的短表示、先前拟合的权重以及名单都可能不同。按人对齐的结果只描述这两个已形成状态下的一次抽样，不能推断若从头采用这种方式，学习效果会怎样。",
            "","[核对脚本](selection.py) · [查阅分配实现](../phase94/plan94.py)"]
    (ROOT/"audit"/"SELECTION.md").write_text("\n".join(lines)+"\n")


if __name__=="__main__":
    main()
