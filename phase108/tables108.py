from plan108 import *
from tables101 import blocks,interval,f,table
import json
import numpy as np


NAMES=dict(last16="连续时段",local="单独转移规则",fixed="固定写法",
           one="独立请求",short="短段",mixed="打散")


def delta(item):
    return interval(np.array(item["interval"])*.01)


def pair(row,rate=True):
    v=np.array(row["means"])
    conv=f if rate else lambda x:f"{x:.2f}"
    fmt=interval(row["long_short"]["interval"]) if rate else delta(row["long_short"])
    return [conv(v[1:4].mean()),conv(v[7:].mean()),fmt]


def write():
    data=json.loads((HERE/"recorded/summary.json").read_text())
    out=["# 达标反馈量与逐点准确率","", "[方案](README.md) · [解读](RESULTS.md) · [数值](recorded/summary.json)","",
         "短为 1–3 个旧领域，长为 7–9 个旧领域。未达者在时间均值中计 128 条。达标率为 %，其差值用百分点。",""]
    for label,code in [("持续达标","stable"),("首次达标","first")]:
        out+=["## "+label,""]
        for tau in ["50","70"]:
            out+=["阈值为 "+tau+"%。反馈量和斜率以请求条数计算，负数表示所需请求减少。",""]
            rows=[]
            for arm,a in data["arms"].items():
                u=a["until"][tau][code]
                rows.append([NAMES[arm],*pair(u["count"],False),delta(u["count"]["slope"]),*pair(u["achieved"])])
            out+=table(["情境","短，条","长，条","长减短，条","每多一域，条","短达标","长达标","达标率差"],rows)
    out+=["## 等量反馈的准确率",""]
    out+=table(["情境","8–32 条均值差","8–128 条均值差","十六点扣起点差","三点扣起点差"],
        [[NAMES[k],*[interval(t[j]["long_short"]["interval"]) for j in ("before32","mean_dense","adjusted_dense")],
         interval(t["effects"]["L"]["long_short"]["interval"])] for k,t in data["arms"].items()])
    for k,t in data["arms"].items():
        out+=["## "+NAMES[k],""]+table(["反馈量","短，%","长，%","差，点"],
               [[p,*pair(v)] for p,v in zip(POINTS,t["per_point"],strict=True)])
    out+=["## 各位置的持续达标时间",""]
    m=data["arms"]["last16"]
    out+=table(["历史数","50% 所需条数","50% 达标率","70% 所需条数","70% 达标率"],
       [[j,*[fmt(m["until"][tau]["stable"][metric]["means"][j]) for tau in ("50","70")
               for metric,fmt in (("count",lambda g:f"{g:.2f}"),("achieved",f))]] for j in range(G)])
    out+=["## 末层与模型实际代号核对",""]+table(["反馈量","一致","总数","一致率，%"],
        [[p,n,d,f(n/d)] for p,(n,d) in zip(POINTS[1:],data["match"],strict=True)])
    out+=blocks("主方案与原三点判据",m)
    (HERE/"TABLES.md").write_text("\n".join(out))


if __name__=="__main__":
    write()
