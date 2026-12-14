"""Build the Chinese result tables from report.py output."""
import json
import numpy as np
from pathlib import Path
from config import POOLS,NAMES,COMPARISONS

HERE=Path(__file__).resolve().parent
d=json.loads((HERE/"recorded/summary.json").read_text())
a=json.loads((HERE/"recorded/audit.json").read_text())
groups=d["groups"]
combo=d["combined"]
labels=dict(zip(NAMES,("普通","原纠错","原场景规则","跨场景普通生成","跨场景规则","GT 原纠错","GT 固定选择","GT 重选规则")))
pools=dict(fresh="上轮跨操作 89",new="新对话 34",prior="更早跨操作 184",extra="活动查询 70",same="同操作 370",
           final="旧任务 448 终点",post="旧任务 448 学完时")
G=("主组","复核组","平均")
rows=["# 纠错规则跨场景迁移的分组结果","",
      "[主报告](RESULTS.md) · [事前方案](README.md) · [复算](REPLAY.md) · [完整数值](recorded/summary.json)","",
      "正确率为百分数，差值以百分点表示。每段对话先合并学习顺序，再按操作等权。两组共享跨操作评分对话，顺序没有增加独立样本数。",""]
add=rows.append


def head(cols,strings):
    add("|"+"|".join(cols)+"|")
    add("|"+"---|"*strings+"---:|"*(len(cols)-strings))


def line(text,numbers):
    add("|"+"|".join(text+[f"{v:.3f}" for v in numbers])+"|")


def values(k):
    return np.array([list(g["pools"][k]["score"].values()) for g in groups])


add("## 整段正确率")
add("")
head(["评分集","组别",*labels.values()],2)
for k,name in pools.items():
    v=values(k)
    for i,u in enumerate([*v,v.mean(0)]):
        line([name,G[i]],u)
add("")
add("## 配对比较")
add("")
add("操作区间与固定操作内对话区间各重抽 4,000 次。两组各自判定，合并区间帮助描述共享对话上的方向。每段等权一列另按对话数加权。")
for k in ("fresh","new","prior"):
    add("")
    add("### "+pools[k])
    add("")
    head(["比较","组","差值","操作下限","操作上限","对话下限","对话上限","每段等权"],2)
    for l,r in COMPARISONS:
        for i,g in enumerate([*groups,combo]):
            s=g["pools"][k]["effects"][l+"-"+r]
            line([labels[l]+" 减 "+labels[r],G[i]],[s["mean"],*s["ci"],*s["within"],s["micro"]])
add("")
add("## 逐操作整段正确率")
for k in ("fresh","new","prior"):
    add("")
    add("### "+pools[k])
    add("")
    head(["操作","段数",*labels.values()],1)
    for i,(name,n) in enumerate(zip(a["names"][k],POOLS[k])):
        line([name,str(n)],[combo["pools"][k]["tasks"][m][i] for m in NAMES])
add("")
add("## 实际写入前后")
add("")
add("每次写入仅对比该次的两套权重。合成对两条均正确才计成功。其他对话取同三项已完成操作各自的留出材料。最后一列还计入没有写入的机会。")
add("")
head(["组别","分支","写入次数","经验数","合成对数","合成前","合成后","其他对话前","其他对话后","差值","含跳过差值"],2)
for i,g in enumerate([*groups,combo]):
    for n,v in g["immediate"].items():
        line([G[i] if i<2 else "合计",labels[n],str(v["accepted"]),str(v["writes"]),str(v["synthetic_pairs"])],
             [*v["pair_success"],*v["heldout"],v["heldout_delta"],v["heldout_all_delta"]])
add("")
add("## 前四项遗忘与纠正")
add("")
add("前四项在即时学习阶段所有策略预测相同。遗忘率为刚学完时正确、最后出错的对话占全部对话的比例，纠正率反之。以各操作等权计算。")
add("")
head(["指标","组别",*labels.values()],2)
for k,title in (("lost","遗忘"),("fixed","纠正")):
    for i,g in enumerate([*groups,combo]):
        line([title,G[i]],[g["retention"][n][k] for n in NAMES])
(HERE/"TABLES.md").write_text("\n".join(rows).rstrip()+"\n")
