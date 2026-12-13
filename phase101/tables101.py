"""Reconstruct tabular metrics and error locations from the published numeric records."""
from measure101 import *
from material101 import DOMAIN

def f(a):
    return f"{100*a:.2f}"


def diff(a):
    return f"{100*a:+.2f}".replace("-","−")


def interval(q):
    return f"{diff(q[0])} [{diff(q[1])}, {diff(q[2])}]"


def table(head,rows):
    return ["|"+"|".join(head)+"|","|"+"|".join(["---"]*len(head))+"|",
        *["|"+"|".join(map(str,r))+"|" for r in rows],""]


def compact(a):
    v=np.asarray(a["curves"])
    return np.stack((v[0],v[1:4].mean(0),v[4:7].mean(0),v[7:].mean(0)))


def blocks(name,t):
    lines=["## "+name,"","每列为相同验证请求的精确意图正确率，单位为 %。",""]
    lines+=table(["历史领域数","0 条","8 条","32 条","128 条","三点均值","减去起点后"],
                 [[h,*map(f,row),f(np.mean(row[1:])),f(np.mean(row[1:])-row[0])]
                  for h,row in enumerate(t["curves"])])
    lines+=["长为先学 7–9 个领域，短为先学 1–3 个。斜率以 1–9 个领域拟合，单位为每多一个领域变化的百分点。区间按领域整块重抽。",""]
    metrics=[("0","0 条"),("8","8 条"),("32","32 条"),("128","128 条"),
             ("early","8、32 条均值"),("M","三点均值"),("L","均值减起点")]
    lines+=table(["指标","长减短","斜率","长减从头学"],
                 [[b,*[interval(t["effects"][a][c]["interval"]) for c in ("long_short","slope","long_reset")]] for a,b in metrics])
    lines+=["按原始领域看扣除起点的长短差、学完各域后和流末的复测。复测排除本域最后到达的顺序。同一请求可贡献多次记录。",""]
    lines+=table(["领域","适应收益长减短，点","首次学完，%","最终，%","最终减学完，点","丢失","恢复"],
            [[d,diff(t["effects"]["L"]["long_short"]["domains"][i]),f(t["early"][i]),
              f(t["late"][i]),diff(t["final_minus_first"]["domains"][i]),*t["per_domain"][i]]
              for i,d in enumerate(DOMAINS)])
    lines+=["每个历史位置对应 10 次重复乘 10 个目标领域。首达以首次达到该阈值的观测点计，未达保留在分母内。",""]
    for threshold,hit in t["threshold"].items():
        lines+=table(["达 "+str(round(float(threshold)*100))+"% 的首次反馈数","0 条","8 条","32 条","128 条","尚未达","已达合计"],
               [[h,*map(f,row),f(1-row[-1])] for h,row in enumerate(hit["first"])])
    lines+=["学过其他领域后的配对变化，单位为百分点。",""]
    lines+=table(["其他领域数","相对刚学完的变化"],[[i+1,interval(c["interval"])] for i,c in enumerate(t["by_lag"])])
    if name:
        hist=t["effects"]["L"]["long_short"]
        lines+=["扣起点的适应差按重复次序为 "+"、".join(map(diff,hist["repeats"]))+" 点。按重复整块重抽为 "+interval(hist["by_repeat"])+" 点。",""]
    return lines


def locations():
    loc=by_domain(targets()[N:])
    dom=np.asarray(DOMAIN)
    y=np.asarray(targets()[N:])
    totals=np.zeros((G,4,len(ARMS),4))
    for rep,s in enumerate(SEEDS):
        a=np.load(HERE/f"recorded/series{rep}.npz",allow_pickle=False)["pred"]
        for roll in range(G):
            order=rotate(mix(s),roll)
            for h,d in enumerate(order):
                idx=loc[d]
                pred=a[roll,3*h:3*h+4][:,:,idx]
                q=dom[pred]
                totals[h]+=np.stack([(pred==y[idx]).mean(2),
                    ((q==d)&(pred!=y[idx])).mean(2),np.isin(q,order[:h]).mean(2),
                    np.isin(q,order[h+1:]).mean(2)],-1)
    totals/=len(SEEDS)*G
    assert np.allclose(totals.sum(-1),1)
    return totals


def main():
    s=json.loads((HERE/"recorded/summary.json").read_text())
    out=["# 每个位置、领域和间隔的读出结果","","[协议](README.md) · [解读](RESULTS.md) · [复核程序](measure101.py)",""]
    v=locations()
    for j,(a,name) in enumerate(zip(ARMS,["受限修订","同位置只初写","全目录学习"],strict=True)):
        t=s["arms"][a]
        assert np.allclose(v[:,:,j,0],t["curves"])
        out+=blocks(name,t)
        out+=["错误去向为事后解释。旧领域随历史增多，不能单凭旧领域占比上升断定发生负迁移。",""]
        out+=table(["历史数","反馈量","正确","域内错","旧领域","其他新领域"],
            [[h,k,*map(f,v[h,i,j])] for h in range(G) for i,k in enumerate(CUTS)])
    (HERE/"TABLES.md").write_text("\n".join(out))


if __name__=="__main__":
    main()
