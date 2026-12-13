from plan109 import *
from tables101 import table,f,interval
import json
import numpy as np


def value(effect,time=False):
    return interval(np.asarray(effect["interval"])*(.01 if time else 1))


def build():
    data=json.loads((HERE/"recorded/summary.json").read_text())
    out=["# 历史材料等量时的反馈需求","", "[设置](README.md) · [解读](RESULTS.md) · [数值](recorded/summary.json)","",
        "截断反馈量的均值和变化都用请求条数。准确率、达标率用 %，差值用百分点。",""]
    metrics={"time50":"持续达 50% 的条数","reached50":"达 50% 的比例","time70":"持续达 70% 的条数",
        "reached70":"达 70% 的比例","M":"三点均值","L":"三点均值减起点",
        "dense":"十六点均值","adjusted":"十六点均值减起点","early":"8–32 条均值"}
    for code,title in [("real","实际历史"),("local","只迁移规则")]:
        rows=[]
        for k,label in (metrics | {str(p):str(p)+" 条" for p in POINTS}).items():
            a=data["effects"][k][code]
            time=k.startswith("time")
            vals=[f"{x:.2f}" if time else f(x) for x in a["means"]]
            rows.append([label,*vals,*[value(a[q],time) for q in ["three_one","nine_three","nine_one"]]])
        out+=["## "+title,""]+table(["指标","1 域","3 域","9 域","3 减 1","9 减 3","9 减 1"],rows)
    out+=["## 拆解真实历史的九减一",""]
    out+=table(["指标","规则贡献","调用贡献","交互项"],
        [[label,*[value(data["effects"][k][q],k.startswith("time")) for q in ("teacher","bank","interaction")]]
           for k,label in metrics.items()])
    out+=["每行固定写入规则，每列固定部署时旧读出的来源。只用对角线判断同预算的真实流。",""]
    for k in ["time50","time70","M","L","dense","adjusted","early"]:
        fmt=(lambda v:f"{v:.2f}") if k.startswith("time") else f
        out+=table([metrics[k],"调用 1 域","调用 3 域","调用 9 域"],
             [["规则来自 "+str(i)+" 域",*map(fmt,r)] for i,r in zip(LEVELS,data["effects"][k]["crossed"],strict=True)])
    out+=["## 选中目标读出的百分比",""]+table(["反馈数","1 域","3 域","9 域"],
        [[p,*map(f,r)] for p,r in zip(POINTS[1:],np.asarray(data["selected"]).T,strict=True)])
    (HERE/"TABLES.md").write_text("\n".join(out))


if __name__=="__main__":
    build()
