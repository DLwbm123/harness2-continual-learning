"""Report retrieval accuracy separately from downstream intent accuracy."""
from plan106 import *
sys.path.insert(1,str(stage(103)))
from tables103 import NAMES,basic,blocks,interval,f,table
import json
import numpy as np

NAMES.update({"auto":"连续时段","fixed":"固定写法","broken":"错配校准","global":"全历史合并",
              "last16":"近 16 条","one":"独立请求","short":"短段","mixed":"打散","learned":"单独转移规则"})


def build():
    s=json.loads((HERE/"recorded/summary.json").read_text())
    out=["# 自选读出的速度、保持与切换","",
         "[设置](README.md) · [结果](RESULTS.md) · [数值](recorded/summary.json)","",
         "准确率单位为 %，差值单位为百分点。M 为三个预算准确率的均值，L 为 M 减去 0 条起点。",""]
    out+=basic(s["arms"]|{"learned":s["recipient"]})
    out+=["主方案与同一批验证题上的对照。斜率差按 1–9 个历史领域计算。",""]
    out+=table(["连续时段减去","三档均值差","128 条差","三档均值差的长减短","L 斜率差"],
          [[NAMES[name[5:]],*[interval(c[v]["interval"]) for v in ["learn","final","interaction"]],
            interval(s["slope_difference"][name[5:]]["interval"]) if name[5:] in s["slope_difference"] else ""] for name,c in s["pairs"].items()])
    out+=["## 是否选中当前正在学习的领域","",
          "每个目标按领域等权。选中后仍可能猜错具体意图。",""]
    out+=table(["顺序","已学领域数","8 条","32 条","128 条"],
          [[NAMES[name],i,*map(f,row)] for name,rows in s["assigned"].items() for i,row in enumerate(rows)])
    out+=["## 领域变动后多久恢复","",
          "完成所有领域后按实际到达顺序分组，连续位置包含第一条。按请求汇总。随机打散后连续同领域的长段很少。",""]
    rows=[]
    for name,counts in zip(["auto","short","mixed"],s["switches"],strict=True):
        for label,(n,a,b,c) in zip(["1","2–4","5–16","17 及以后"],counts,strict=True):
            rows.append([NAMES[name],label,n,*[f(i/n) if n else "无" for i in [a,b,c]]])
    out+=table(["顺序","同域内位置","重复计数","选对领域","意图准确率","单请求意图准确率"],rows)
    for k,v in s["arms"].items():
        out+=blocks(NAMES[k],v)
    (HERE/"TABLES.md").write_text("\n".join(out))


if __name__=="__main__":
    build()
