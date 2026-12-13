"""Display every declared contrast, including analyses that fail."""
from plan98 import ROOT
from tables94 import TITLES,table,pct,ci,rate,show
from collections import Counter
import json
import sys

NAMES=dict(swap="等量交换",current="仅即时",both="原始相加",low="最低分差",
           bounded="只限额",large="不限制交换量",shift="成对错配")


def render(d):
    c=d["cost"]
    native=c["native"]
    arms=c["arms"]
    number=99 if native else 98
    lines=[f"# 第 {number} 阶段 · 名额交换对新请求的作用","",
           "比例均为百分数，差值均为百分点。正值表示等量交换正确率更高。方括号表示按来源配对重抽的双侧 95% 经验区间。第 0 批同样全读，以下正确率均不含这一批。",""]
    if native:
        lines+=["交付和不查长提示的短预测均由模型实际生成。用来分配名额的临时读出只在实际表示上计算分数。",""]
    else:
        lines+=["所有读出使用历史模型的缓存表示。四种重排使用相同的训练请求。",""]
    for w,r in d["worlds"].items():
        z=r["summary"]
        v={a:Counter(b) for a,b in r["usage"].items()}
        steps=[q for o in r["orders"] for q in o["steps"] if q["t"]>=3]
        n=sum(q["n"]//5 for q in steps)
        keys=("served","fine","solo","solo_fine","affected")
        lines+=["## "+TITLES[w],"",
                f"有 {z['served']['n']:,} 次非首批交付，每种策略另查阅 {v['swap']['warm_q']:,} 条长提示。"
                f"第 3–6 批共 {z['solo']['n']:,} 次短预测，其中第 4–6 批有 {z['affected']['n']:,} 次。",""]
        lines+=table(["策略","第 1–6 批交付","精确意图","第 3–6 批短","短精确意图","第 4–6 批短"],
                     [[NAMES[a],*[rate(z[k],a) for k in keys]] for a in arms])
        def effects(a):
            key="swap-"+a
            return [NAMES[a],ci(z["served"]["diff"][key]),show(z["served"],key),
                    ci(z["solo"]["diff"][key]),show(z["solo"],key),ci(z["affected"]["diff"][key])]
        lines+=table(["等量交换减对照","交付差","赢 / 输","第 3–6 批短差","赢 / 输","第 4–6 批短差"],
                     [effects(a) for a in arms[1:]])
        if w=="moving":
            lines+=["主表按原始领域重抽。改按 150 个细意图重抽时，第 3–6 批相对仅即时的短预测差为 "+
                    ci(z["solo_intents"]["diff"]["swap-current"])+"。",""]
        lines+=["### 改变了多少名额","",
                f"第 3–6 批共 {n:,} 个长视图名额。每条路径都先在自己的历史上计算一次仅即时分配。"
                "变动数表示本次决定改变了多少名额，不包含以前的分配已经改变读出造成的差别。后四列是各分差组的实际查阅数。",""]
        rows=[]
        for a in arms:
            moves=[q["changed"][a]["different"] for q in steps]
            rows.append([NAMES[a],f"{sum(v>0 for v in moves)} / {len(moves)}",sum(moves),pct(sum(moves),n),max(moves),
                         *[sum(q["activity"][a][g] for q in steps) for g in range(4)]])
        lines+=table(["策略","改动批次","变动数","比例","最大单批变动","0–10%","10–20%","20–40%","40–100%"],rows)
        lines+=["### 每次交换和实际净增","",
                "组号 0 到 3 从低到高。最后一列是各自完整路径相对仅即时的下一批短预测净增，包含更早的差异。末批没有下一批。",""]
        detail=[]
        for order in r["orders"]:
            for t in range(3,7):
                step=order["steps"][t]
                change=step["changed"]["swap"]
                flow="—" if not change["count"] else f"{change['source']} → {change['destination']}"
                pred=step["correct"]
                answer=step["short"]
                later=order["steps"][t+1]["short"] if t<6 else None
                detail.append([order["seed"],t,flow,change["count"],round(change["value"],4),
                               pred["swap"]-pred["current"],answer["swap"]-answer["current"],
                               later["swap"]-later["current"] if later else "—"])
        lines+=table(["种子","批号","从哪组给哪组","名额","交换分值","交付净增","本批短净增","下一批短净增"],detail)
        if native:
            lines+=["### 同顺序的缓存与实际推理",""]
            lines+=table(["方法","交付一致率","短一致率","查阅交并比"],
                         [[NAMES[a],pct(u["agreement"],u["n"]),pct(u["short"],u["n"]),
                           pct(u["intersection"],u["union"])] for a,u in r["agreement"].items()])
        lines+=["### 成本","",
                "按各方案单独部署计，包含共同的第 0 批。累计用时未计入加载、落盘等进程开销，缓存路径不计算原始模型前向。",""]
        lines+=table(["方法","输入词元","前向秒","拟合秒","控制秒","临时拟合次数","临时秒","合计秒"],
                     [[NAMES[a],p.get("tokens","—"),round(p["forward"],2) if native else "—",
                       round(p["fit"],2),round(p["controller"],2),p["auxiliary_fits"],
                       round(p["auxiliary"],2),round(p["seconds"],2)] for a,p in v.items()])
    lines+=["## 整个运行","",
            f"程序记录 {c['seconds']:,.1f} 秒，PyTorch 峰值分配 {c['peak']/2**30:.2f} GiB。"]
    if native:
        lines+=[f"本地模型实际处理 {sum(p['n'] for p in c['parts']):,} 个提示，合计 {sum(p['tokens'] for p in c['parts']):,} 个输入词元。"]
    lines+=["","[判据](README.md) · [结论](RESULTS.md) · [公开统计](recorded/summary.json)"]
    return "\n".join(lines)+"\n"


if __name__=="__main__":
    assert sys.argv[1:] in (["98"],["99"])
    p=ROOT/("phase"+sys.argv[1])
    (p/"DETAILS.md").write_text(render(json.loads((p/"recorded"/"summary.json").read_text())))
