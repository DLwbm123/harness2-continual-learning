"""Render pre-specified results and descriptive diagnostics from the public numeric ledger."""
import json
import sys
from collections import Counter
from plan94 import ARMS,ACTIVE,GROUPS,ROOT,gain,schedule

TITLES={"bank":"BANKING77","moving":"动态 CLINC150"}
NAMES=dict(both="即时和延迟",current="只用即时",shift="错配延迟",low="最低分差",
           prior="只探索和排序",later="只用延迟",churn="延迟变化量加即时",trim="可少查")


def pct(n,d):
    return f"{100*n/d:.2f}" if d else "—"


def ci(x):
    if x[1] is None:
        return "—"
    return f"{x[0]*100:+.2f} [{x[1]*100:+.2f}, {x[2]*100:+.2f}]"


def rate(d,a):
    return pct(d["correct"][a],d["n"])


def show(d,pair):
    c=d["discordant"]
    return f"{c.get(pair+'_win',0)} / {c.get(pair+'_loss',0)}"


def table(header,rows):
    return ["|"+"|".join(header)+"|","|"+"---|"*len(header)]+[
        "|"+("|".join(str(x) for x in row))+"|" for row in rows]+[""]


def attribution(orders,steps):
    """How much would the current-only rule move under the very same live D history?"""
    source=[[0]*4 for _ in range(6)]
    replaced=0
    budget=0
    adopted=0
    q=0
    marginal=[Counter() for _ in GROUPS]
    for order in orders:
        seed=order["seed"]
        past=[]
        for t,batch in enumerate(order["steps"]):
            if not t:
                continue
            control=steps[seed][t]["methods"]["both"]["control"]
            query=[row[0] for row in control["now"]]
            for g in GROUPS:
                source[t-1][g]+=query[g]
            if t>=3:
                values=[gain([v[g] for v in past[-3:]]) for g in GROUPS]
                idx,cells=schedule(seed,t,list(range(batch["n"])),values,"current")
                # Within-cell order is common. Different quotas yield nested samples.
                counter=Counter(cells[i] for i in idx)
                replaced+=sum(max(0,query[g]-counter[g]) for g in GROUPS)
                budget+=sum(query)
                assert len(idx)==sum(query)
            if t>=2:
                for g,eff in enumerate(batch["effects"]):
                    m=marginal[g]
                    m.update(eff)
                    m["strict"]+=int(eff["visible"]*eff["joint"]>0)
                    m["opposite"]+=int(eff["visible"]*eff["joint"]<0)
                    m["total"]+=1
            if t<=5:
                adopted+=batch["adopt"]["both"]
                q+=batch["query"]["both"]
            past.append(control["now"])
    return dict(moved=replaced,budget=budget,rejected=q-adopted,source=q,
                cells=source,effects=marginal)


def render(report):
    data=report["worlds"]
    cost=report["cost"]
    native=cost["native"]
    stage=95 if native else 94
    arms=ACTIVE if native else ARMS
    steps=dict(zip(cost["seeds"],cost["steps"],strict=True))
    lines=[f"# 第 {stage} 阶段 · 逐项复核","",
           "首批为第 0 批，统一全读。后六批按各自历史交付。完整主指标要求当前和下一版都分派到正确队列。表内准确率和比例均为百分数，差值为百分点。正值表示前者更高。方括号为整块配对重抽的双侧 95% 经验区间。各重排重复使用同一训练语料，行数不能当成独立样本量。",""]
    if native:
        lines+=["交付和短输出使用实际生成的一个词元。仅采用写入与分组干预是基于实际表示的解析对照。",""]
    else:
        lines+=["所有带适配的预测都由冻结特征和参数算出。只有首批交付用未改动时的原生代号。",""]
    for w,r in data.items():
        d=r["summary"]
        v={a:Counter(u) for a,u in r["usage"].items()}
        served=d["served"]
        solo=d["solo"]
        orders=r["orders"]
        info=attribution(orders,steps)
        lines+=["## "+TITLES[w],"",
                f"共 {len(orders)} 种顺序。第 1–6 批交付 {served['n']:,} 条。第 3–6 批短答案 {solo['n']:,} 条。实际采用计入长短答案相同且控制器选择长视图的情况。",""]
        lines+=table(["控制器","后六批交付","精确意图","应改变","应保持","末四批交付","末四批单用短","短精确意图","后六批查阅数","采用率","换答案数"],
                     [[NAMES[a],*[rate(d[k],a) for k in ("served","fine","changed","stable","late","solo","solo_fine")],
                       v[a]["warm_q"],pct(v[a]["warm_kept"],v[a]["warm_q"]),v[a]["replaced"]] for a in arms])
        lines+=["### 主方法相对各对照",""]
        lines+=table(["对照","后六批交付差","赢 / 输","末四批单用短差","赢 / 输","末四批单用短的精确意图差"],
                     [[NAMES[a],ci(served["diff"]["both-"+a]),show(served,"both-"+a),
                       ci(solo["diff"]["both-"+a]),show(solo,"both-"+a),
                       ci(d["solo_fine"]["diff"]["both-"+a])] for a in arms[1:]])
        if not native:
            lines+=[f"允许少查相对主方法的交付差是 {ci(served['diff']['trim-both'])}。"
                    f"相对最低分差是 {ci(served['diff']['trim-low'])}。"
                    f"只用即时收益相对最低分差是 {ci(served['diff']['current-low'])}。",""]
        lines+=["### 未用于答复的材料值得写入吗","",
                f"第 1–5 批共查 {info['source']:,} 条，其中 {info['rejected']:,} 条选择交付短视图。"
                "从同一更新前状态只撤去这些长视图，观察下一批新请求。两条路径保留相同的当前短表示及回执。",""]
        comp=[]
        for key,name in (("teach","两版都对"),("teach_fine","精确意图"),("exposed","仅有撤去记录的批次")):
            y=d[key]
            if not y["n"]:
                continue
            comp.append([name,y["n"],rate(y,"complete"),rate(y,"adopted"),
                         ci(y["diff"]["complete-adopted"]),show(y,"complete-adopted") if key!="teach_fine" else "—"])
        lines+=table(["下一批单用短","预测数","全写","只写采用","差值","赢 / 输"],comp)
        if native:
            lines+=[f"若用实际短词元和只写采用的解析预测相比，差值为 {ci(d['teach']['diff']['native-adopted'])}。"
                    "两侧生成方式不同，正式判断仍取两边都用解析预测。",""]
        if w=="moving":
            lines+=["按 150 个意图重新分组时，主方法交付相对最低分差为 "+ci(d["served_intents"]["diff"]["both-low"])+
                    "，单用短相对即时和错配分别为 "+ci(d["solo_intents"]["diff"]["both-current"])+" 和 "+
                    ci(d["solo_intents"]["diff"]["both-shift"])+"，全写相对只写采用为 "+
                    ci(d["teach_intents"]["diff"]["complete-adopted"])+"。主表按 10 个原始领域重抽。",""]
        if not native:
            z=d["grid"]
            lines+=["### 同一条主路径上的四种搭配","",
                    f"在第 3–6 批另外读取 {sum(q['extra_views'] for order in orders for q in steps[order['seed']]):,} 行缓存。"
                    "初始读出已学完首批。初始控制器采用最低分差与未更新门槛。当前版本均取主方法本批开始时的状态。",""]
            lines+=table(["控制器","初始读出","当前读出","读出差"],
                         [["初始",rate(z,"initial"),rate(z,"readout"),ci(z["diff"]["readout-initial"])],
                          ["当前",rate(z,"controller"),rate(z,"both"),ci(z["diff"]["both-controller"])],
                          ["控制器差",ci(z["diff"]["controller-initial"]),ci(z["diff"]["both-readout"]),ci(z["diff"]["interaction"])]])
            lines+=["右下角是交互项。这一分解只替换当前部署组件，历史学习路径相同。",""]
        lines+=["### 延迟信号改变了多少分配","",
                f"保持主方法已经形成的即时收益、当批分差和探索顺序不变，只在决定名单时把延迟项置零。第 3–6 批有 {info['moved']:,} / {info['budget']:,} 个查询名额换了人（{pct(info['moved'],info['budget'])}%）。这是同状态下的补充解释，主对照只用即时收益时始终维护独立历史。",""]
        matrix=[]
        for t,groups in enumerate(info["cells"],1):
            matrix.append([t,*groups,sum(groups),sum(order["steps"][t]["adopt"]["both"] for order in orders),
                           sum(order["steps"][t]["query"].get("trim",0) for order in orders) if not native else "—"])
        lines+=table(["来源批","0–10%","10–20%","20–40%","40–100%","总查阅","总采用","少查版查阅"],matrix)
        lines+=["每次从同一状态只撤去一个组的长视图，比较下一批无帮助的短预测。正值表示保留该组更好。回执列是学习时可见的净胜，后两项只在评分时核对。末列按来源批和重排计数，只要一个净胜为零就记为含零。每组的贡献有重叠。",""]
        lines+=table(["组","来源条数","预测不同数","粗回执净胜","两版净胜","精确净胜","回执与两版同号 / 反号 / 含零"],
                     [[name,e["source"],e["different"],e["visible"],e["joint"],e["fine"],
                       f"{e['strict']} / {e['opposite']} / {e['total']-e['strict']-e['opposite']}"]
                      for name,e in zip(("0–10%","10–20%","20–40%","40–100%"),info["effects"],strict=True)])
        per=[]
        for order in orders:
            batches=order["steps"]
            def correct(a,col="correct",start=1):
                return sum(q[col][a] for q in batches[start:])
            per.append([order["seed"],correct("both"),correct("both")-correct("low"),correct("both")-correct("current"),
                        correct("both","short",3)-correct("current","short",3),
                        correct("both","short",3)-correct("shift","short",3),
                        correct("complete","teach",2)-correct("adopted","teach",2)])
        lines+=["### 每个顺序上的净增次数",""]
        lines+=table(["种子","交付正确","比最低分差","比只用即时","末四批短比即时","末四批短比错配","全写比只写采用"],per)
        by_batch=[]
        for t in range(7):
            obs=[order["steps"][t] for order in orders]
            def total(field,arm):
                return sum(u[field][arm] for u in obs)
            by_batch.append([t,sum(u["n"] for u in obs),*[total("correct",a) for a in ACTIVE],
                             *[total("short",a) if t else "—" for a in ACTIVE[:3]],
                             total("teach","complete")-total("teach","adopted") if t>=2 else "—"])
        lines+=table(["批号","人数","交付","即时","错配","最低分差","主短","即时短","错配短","上一批全写净胜"],by_batch)
        if native:
            lines+=["### 缓存路径和实际运行","",
                    "只看第 1–6 批。前三个比例比较两次独立学习路径。后两项在实际推理时拿同一表示、同一矩阵就地核对解析最大项，分母分别是全部短调用、实际选中的长调用。",""]
            lines+=table(["方法","交付相同","短相同","查询交并比","同状态短相同","同状态长相同"],
                         [[NAMES[a],pct(h["agreement"],h["n"]),pct(h["short"],h["n"]),
                           pct(h["intersection"],h["union"]),pct(h["short_same_state"],h["n"]),
                           pct(h["long_same_state"],h["queries"])] for a,h in r["agreement"].items()])
        lines+=["### 每个策略独立运行的成本口径","",
                "计入第 0 批。读出拟合、控制和临时更新以秒计，控制包括打分及临时预测。全写对只写采用的额外拟合单列为诊断，未进入方法合计。读出系数按一个运行状态计，历史为学习器记录的张量字节，不含基础模型、临时工作区和控制器的容器开销。",""]
        if native:
            lines+=["首批实际只做一次，核算每条路径时均计入。不含加载、日志写入和诊断拟合。",""]
        else:
            lines+=["缓存只核算读取表示后的计算，没有实际提示词元和模型前向计时。",""]
        lines+=table(["策略","输入词元","前向秒","拟合秒","控制秒","临时拟合次数","临时秒","合计秒","诊断秒","读出系数","历史 MiB"],
                     [[NAMES[a],u.get("tokens","—"),round(u["forward"],2) if native else "—",
                       round(u["fit"],2),round(u["controller"],2),u["auxiliary_fits"],round(u["auxiliary"],2),
                       round(u["seconds"],2),round(u["diagnostic"],2),u["params"],round(u["archive"]/2**20,2)]
                      for a,u in v.items()])
        lines+=[f"仅采用的临时分支因跨版本邻居不足而退回兼容首选的次数为 {v['both'].get('fallback',0)}。",""]
    lines+=["## 整个运行","",
            f"程序记录 {cost['seconds']:,.1f} 秒，PyTorch 峰值分配 {cost['peak']/2**30:.2f} GiB。"]
    if native:
        lines+=[f"本地模型实际处理 {sum(p['n'] for p in cost['parts']):,} 个提示，输入 {sum(p['tokens'] for p in cost['parts']):,} 个词元。"]
    lines+=["","[判据和限制](README.md) · [结论](RESULTS.md) · [可回放统计](recorded/summary.json)"]
    return "\n".join(lines)+"\n"


if __name__=="__main__":
    assert sys.argv[1:] in (["94"],["95"])
    p=ROOT/("phase"+sys.argv[1])
    (p/"DETAILS.md").write_text(render(json.loads((p/"recorded"/"summary.json").read_text())))
