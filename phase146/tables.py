"""Turn anonymous paired results into review tables."""
from pathlib import Path
import json
import numpy as np
from config import NAMES,COMPARISONS
from report import POOLS

here=Path(__file__).resolve().parent
data=json.loads((here/"recorded/summary.json").read_text())
sides=json.loads((here/"recorded/sides.json").read_text())
names=json.loads((here/"recorded/audit.json").read_text())["names"]
groups=data["groups"]
combined=data["combined"]
titles=dict(zip(NAMES,("普通","原纠错","原规则","同位置纠错","同位置原规则","无关细节","保留关系","仅伴随证据",
                       "GT 纠错","GT 无关细节","GT 保留关系")))
pools=dict(second="第二项服务 220",first="首项服务 177（事后复核）",fresh="原题 89",new="原题 34",
           prior="原题 184",extra="活动查询 70",same="同操作 370",final="旧任务 448 终点",post="旧任务 448 即时")
cohorts=("主组","复核组","合并")
out=["# 保留成对角色的跨操作结果","",
     "[研究结论](RESULTS.md) · [主测方案](README.md) · [补充方案](SUPPLEMENT.md) · [复算](REPLAY.md) · [完整统计](recorded/summary.json)","",
     "准确率和错误率为百分数，差值单位为百分点。相同题目的不同顺序先平均，再按操作等权。首项服务来自既有内部留出，单列为事后复核。",""]
add=out.append


def head(labels,n):
    add("|"+"|".join(labels)+"|")
    add("|"+"---|"*n+"---:|"*(len(labels)-n))


def row(keys,values):
    add("|"+"|".join(keys+[f"{v:.3f}" for v in values])+"|")


add("## 四个写入机会的合计使用量")
add("")
head(["组","指标",*titles.values()],2)
for i,g in enumerate([*groups,combined]):
    row([cohorts[i],"写入数"],g["counts"])
add("")
add("## 撤去旧经验后的整段正确率")
add("")
head(["对话","组别",*titles.values()],2)
for k,title in pools.items():
    vals=np.array([list(g["pools"][k]["score"].values()) for g in groups])
    for i,v in enumerate([*vals,vals.mean(0)]):
        row([title,cohorts[i]],v)
add("")
add("## 两种服务位置上的差值")
add("")
add("每种区间重抽 4,000 次。操作区间是主判据，两组分别判断。合并区间仅描述共同题目上的差值。")
for k in ("second","first"):
    add("")
    add("### "+pools[k])
    add("")
    head(["比较","组别","差值","操作下限","操作上限","对话下限","对话上限","对话等权","改变段数"],2)
    for a,b in COMPARISONS:
        for i,g in enumerate([*groups,combined]):
            s=g["pools"][k]["effects"][a+"-"+b]
            row([titles[a]+" 减 "+titles[b],cohorts[i]],[s["mean"],*s["ci"],*s["within"],s["micro"],s["distinct_changed"]])
add("")
add("## 逐项整段正确率")
for k in ("second","first","fresh","new","prior"):
    add("")
    add("### "+pools[k])
    add("")
    head(["操作","段数",*titles.values()],1)
    for i,n in enumerate(POOLS[k]):
        row([names["second" if k=="first" else k][i],str(n)],[combined["pools"][k]["tasks"][a][i] for a in NAMES])
add("")
add("## 每对角色中恰有一项已给出的回合")
add("")
add("每个适用回合的每对角色有相同权重。误报和漏报可能同时发生。两侧同时正确及分类型统计为事后诊断。")
add("")
head(["对话","分支","误报","漏报","两侧同时正确","地点同时正确","日期同时正确"],2)
for k in ("second","first"):
    for a in NAMES:
        m=combined["role"][k][a]
        hit=[np.mean([g[a][t]["joint_rate"] for g in sides[k]]) for t in ("all","place","date")]
        row([pools[k],titles[a]],[m["early"],m["miss"],*hit])
add("")
add("## 实际写入时的即时变化")
add("")
add("每次以相同的合成正负对检验写入前后及无关细节对照的权重。另一项检查在此前三项操作的留出对话上计算。GT 与无 GT 写入集合不同。")
add("")
head(["组","分支","写入机会","经验数","伴随证据","合成前","合成后","无关细节后","留出前","留出后","含跳过变化"],2)
for i,g in enumerate([*groups,combined]):
    for n,v in g["immediate"].items():
        row([cohorts[i],titles[n]],[v["accepted"],v["writes"],v["direct"],*v["joint_rates"],*v["heldout"],v["heldout_all_delta"]])
add("")
add("## 前四项保持情况")
add("")
add("刚学完时正确、最终错误的对话占比为遗忘，反向为修复。均对全部对话计分。")
add("")
head(["组别","指标",*titles.values()],2)
for i,g in enumerate([*groups,combined]):
    for k,name in (("lost","遗忘"),("fixed","修复")):
        row([cohorts[i],name],[g["retention"][n][k] for n in NAMES])
(here/"TABLES.md").write_text("\n".join(out).rstrip()+"\n")
