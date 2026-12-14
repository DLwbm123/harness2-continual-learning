"""Format public results for the two training panels and their shared evaluation."""
import json
from pathlib import Path
from settings import NAMES,FRESH

HERE=Path(__file__).resolve().parent
data=json.loads((HERE/"recorded"/"summary.json").read_text())
ops=json.loads((HERE/"recorded"/"audit.json").read_text())["names"]
g=data["groups"]
m=data["combined"]
lines=["# GT 跨操作效用筛选的分组结果","",
       "[结论](RESULTS.md) · [事前方案](README.md) · [复算](REPLAY.md) · [完整数值](recorded/summary.json)","",
       "正确率均为百分数，差值单位为百分点。等量随机为四次抽样的平均成绩。所有列先对每段对话合并学习顺序，再按操作等权。两组共同使用 89 段新题、184 段跨操作旧题和 70 段同类旧题。","",
       "## 四个分支","",
       "|评分池|训练组|普通|等量随机|R/P 与仲裁|GT 选择|GT 减普通|GT 减随机|GT 减 R/P|",
       "|---|---|---:|---:|---:|---:|---:|---:|---:|"]
def table(items):
    lines.append("|"+"|".join(str(z) for z in items)+"|")

for k,desc in [("fresh","新操作 89"),("prior","跨操作旧题 184"),("extra","活动查询旧题 70"),("same","旧题 370"),
               ("final","旧任务 448 终点"),("post","旧任务 448 刚学完")]:
    both=[a["pools"][k]["score"] for a in g]
    avg={n:sum(row[n] for row in both)/2 for n in NAMES}
    for tag,row in zip(("主组","复核","平均"),both+[avg]):
        table([desc,tag]+[f"{row[n]:.3f}" for n in NAMES]+[f"{row['gt']-row[n]:+.3f}" for n in NAMES[:3]])
lines+=["","## 89 段新题的配对差值","",
        "操作区间与固定操作内对话区间各重抽 4,000 次。合并行先对两组的同一对话取平均。稳定提升按两个训练组各自的操作区间判断。","",
        "|GT 减去|组|均值|操作 95%|操作内对话 95%|逐段等权差值|","|---|---|---:|---:|---:|---:|"]
def interval(v):
    return f"[{v[0]:+.3f}, {v[1]:+.3f}]"
for i,tag in enumerate(("主组","复核","合并")):
    entry=g[i]["pools"]["fresh"] if i<2 else m["shared"]["fresh"]
    for k,title in zip(NAMES[:3],("普通","等量随机","R/P 与仲裁")):
        a=entry["gt_minus"][k]
        table([title,tag,f"{a['mean']:+.3f}",interval(a["ci"]),interval(a["within"]),f"{a['micro']:+.3f}"])
lines+=["","四个随机重复在同一批新题上的两组平均分分别为 "+"、".join(f"{s:.3f}%" for s in entry["draws"])+"。","",
        "## 新操作逐项结果","",
        "|操作|段数|普通|等量随机|R/P 与仲裁|GT 选择|GT 减普通|GT 减随机|","|---|---:|---:|---:|---:|---:|---:|---:|"]
a=m["shared"]["fresh"]
for i,name in enumerate(ops):
    table([name,FRESH[i]]+[f"{a['task_scores'][k][i]:.3f}" for k in NAMES]+[f"{a['gt_minus'][k]['tasks'][i]:+.3f}" for k in NAMES[:2]])
lines+=["","### 影响集中度，事后分析","",
        "按同一段在不同组和学习顺序中重复计数。只列 GT 相对普通改变过整段结果的对话，不列文本、用户、原始索引。末列对该操作剩余对话重新平均，所有主结果保留全部对话。","",
        "|所在操作|改对次数|改错次数|对总差值贡献|去掉这一段后的总差值|","|---|---:|---:|---:|---:|"]
for z in a["affected"]:
    table([ops[z["operation"]],z["corrected"],z["lost"],f"{z['points']:+.3f}",f"{z['without_conversation']:+.3f}"])
lines+=["","## 筛选表现与不同对话上的即时效果","",
    "试写是在同一窗口中追加一对或两对纠错行，使用已有写入状态。筛选集与同操作留出对话都按窗口、操作等权。胜、平、负按每次写入后相对未写入的留出对话得分计。","",
    "|组|窗口数|候选出现数|试写组合|有正收益的组合|写入窗口|GT 写入对数|R/P 写入对数|",
    "|---|---:|---:|---:|---:|---:|---:|---:|"]
e=[z["exposure"] for z in g]+[m["exposure"]]
for tag,z in zip(("主组","复核","合计"),e):
    table([tag]+[z[k] for k in ["windows","eligible","searched","beneficial","active","gt_pairs","rp_pairs"]])
lines+=["","|组|范围|筛选前|筛选后|增加|同操作留出前|留出后|增加|胜 / 平 / 负|","|---|---|---:|---:|---:|---:|---:|---:|---:|"]
for tag,z in zip(("主组","复核","合计"),e):
    for kind,title in (("written","已写入"),("all_windows","含跳过")):
        v=z[kind]
        p,q=v["probe_rate"],v["near_rate"]
        table([tag,title,f"{p[0]:.3f}",f"{p[1]:.3f}",f"{p[1]-p[0]:+.3f}",f"{q[0]:.3f}",f"{q[1]:.3f}",f"{q[1]-q[0]:+.3f}",
                " / ".join(map(str,v["near_wtl"]))])
lines+=["","## 旧任务保持","",
        "前四项刚学完时四个分支的判断完全一致。下表中正确转错、错误转对的分母为前四项全部对话，每项等权。末列为前七项最终减刚学完的平均差值。","",
        "|组|分支|前四项正确转错|前四项错误转对|前七项净变化|","|---|---|---:|---:|---:|"]
for i,title in enumerate(("主组","复核")):
    for k,v in zip(NAMES,("普通","等量随机","R/P 与仲裁","GT 选择")):
        a=g[i]["retention"][k]
        table([title,v,f"{a['first4_lost']:.3f}",f"{a['first4_fixed']:.3f}",f"{a['first7_net']:+.3f}"])
(HERE/"TABLES.md").write_text("\n".join(lines)+"\n")
