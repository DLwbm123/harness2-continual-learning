"""Compact timing, paired contacts, effect sizes and uncertainty for both implementations."""
from plan96 import MAIN,ARMS,ROOT
from measure96 import PAIRS
from tables94 import pct,ci,table,rate,show,TITLES
import json
import sys

NAMES=dict(early="初始",fresh="更新",previous="少学一批",instant="只用即时",
           own="自己选",assigned="外层控制器选",flip="答案改变优先",random="随机")


def render(report):
    cost=report["cost"]
    native=cost["native"]
    arms=MAIN if native else ARMS
    pairs=PAIRS[:1] if native else PAIRS
    stage=97 if native else 96
    lines=[f"# 第 {stage} 阶段 · 共用执行模型的逐项比较","",
           "只改变外层提出的名单。第 2–5 批各次干预都从相同的受教者状态开始。下一批仅用短输入。交付和下一批是两组不同的问题，表内只在同一组内比较方案。"
           "每次使用完整的当前队列与下一版队列检验是否都对。表内比例是百分数，差值是百分点，方括号为按来源整块配对重抽的双侧 95% 经验区间。",""]
    if native:
        lines+=["名单从上次的冻结表示记录中直接提取。所有答题和下一批短输入均在本地模型上实际运行。",""]
    else:
        lines+=["本次使用缓存表示和各自参数计算代号。相同问题在四个重排中重复出现，始终跟随各自来源整块重抽。",""]
    for w,r in report["worlds"].items():
        d=r["summary"]
        n=r["overlap"]["fresh"]
        now=d["now"]
        future=d["future"]
        lines+=["## "+TITLES[w],"",
                f"每种方案都在 {now['n']:,} 条中选择 {n:,} 条供受教方读取长输入。下一批合计 {future['n']:,} 条。"
                "重合率为各方案所选名单中也被更新提议者选中的比例。粗队列列仅要求满足当前这版。",""]
        lines+=table(["选材料的一方","与更新重合","当批两版","当批精确","当批粗队列","下一批两版","下一批精确","下一批粗队列"],
                     [[NAMES[a],pct(r["overlap"][a],n),*[rate(d[key],a) for key in
                       ("now","now_fine","now_weak","future","future_fine","future_weak")]] for a in arms])
        lines+=["### 对受教者的效果",""]
        paired=[]
        for a,b in pairs:
            tag=a+"-"+b
            prefix="late_" if b=="instant" else ""
            p=d[prefix+"now"]
            q=d[prefix+"future"]
            paired.append([NAMES[a]+" − "+NAMES[b],ci(p["diff"][tag]),show(p,tag),
                           ci(q["diff"][tag]),show(q,tag)])
        lines+=table(["前者相对后者","当批差","赢 / 输","下一批差","赢 / 输"],paired)
        if not native:
            lines+=["更新相对只用即时收益的提议者，限第 4–5 批及其下一批。更早的分配尚不能影响提出方的读出。其他行使用全部四次提议。",""]
        lines+=["更新减初始在精确意图上，当批为 "+ci(d["now_fine"]["diff"]["fresh-early"])+
                "，下一批为 "+ci(d["future_fine"]["diff"]["fresh-early"])+"。",""]
        if w=="moving":
            lines+=["主表按 10 个原始领域整块重抽。若按 150 个细意图重抽，更新减初始当批为 "+
                    ci(d["now_intents"]["diff"]["fresh-early"])+"，下一批为 "+
                    ci(d["future_intents"]["diff"]["fresh-early"])+"。",""]
        lines+=["### 同一受教方的成对记录",""]
        per=[]
        for order in r["orders"]:
            steps=order["steps"]
            for t in range(2,6):
                p,q=steps[t:t+2]
                per.append([order["seed"],t,p["n"]//5,p["intersection"]["early"],p["n"],
                            p["now"]["early"],p["now"]["fresh"],p["now"]["fresh"]-p["now"]["early"],
                            q["n"],q["future"]["early"],q["future"]["fresh"],
                            q["future"]["fresh"]-q["future"]["early"]])
        lines+=table(["种子","提出时点","名额","同选","当批人数","初始正确","更新正确","净增",
                      "下一批人数","初始正确","更新正确","净增"],per)
        if native:
            lines+=["### 两种实现的核对",""]
            lines+=table(["提议","当批输出一致率","下一批输出一致率"],
                         [[NAMES[a],pct(h["now"],h["now_n"]),pct(h["future"],h["future_n"])]
                          for a,h in r["agreement"].items()])
            lines+=["### 实际消耗","",
                    "共同路径含原有选择与学习，包括首批和末批，实际只运行一次。两项提议成本均为共同路径之外增加的当批长提示、下一批短提示和一次性学习。",""]
            usage=r["usage"]
            def bill(a):
                part=usage[a]
                return ["受教方共同路径" if a=="trajectory" else NAMES[a],
                        part["n"],part["tokens"],round(part["seconds"],2),
                        round(usage["history_own" if a=="trajectory" else a]["fit"],2)]
            lines+=table(["组成","请求数","输入词元","前向秒","拟合秒"],[bill(a) for a in ("trajectory",*MAIN)])
        else:
            lines+=["### 单次干预重新拟合的时间","",
                    "自己选择直接沿用受教者的主路径。其他方案分别复制同一个受教者。表中含复制和拟合，不含模拟查阅。",""]
            lines+=table(["提议","更新次数","累计秒"],
                         [[NAMES[a],r["usage"][a]["updates"],round(r["usage"][a]["fit"],2)]
                          for a in ARMS if a!="own"])
    lines+=["## 整体成本","",f"程序记录 {cost['seconds']:,.1f} 秒，PyTorch 峰值分配 {cost['peak']/2**30:.2f} GiB。"]
    if native:
        lines+=[f"本地实际处理 {sum(p['n'] for p in cost['parts']):,} 个提示和 {sum(p['tokens'] for p in cost['parts']):,} 个输入词元。"]
    lines+=["","[检验规则](README.md) · [结论](RESULTS.md) · [统计](recorded/summary.json)"]
    return "\n".join(lines)+"\n"


if __name__=="__main__":
    assert sys.argv[1:] in (["96"],["97"])
    p=ROOT/("phase"+sys.argv[1])
    (p/"DETAILS.md").write_text(render(json.loads((p/"recorded"/"summary.json").read_text())))
