from plan111 import *
from tables101 import table,blocks,interval,f
import numpy as np
import json


def fmt(q,requests=True):
    return interval(np.array(q)*(.01 if requests else 1.))


def summary(t):
    out=table(["历史数","稳定 50%，条","达标率，%","稳定 70%，条","达标率，%","三档扣起点，%","十六档扣起点，%"],
        [[h,*[render(t["until"][tau]["stable"][kind]["means"][h]) for tau in ("50","70")
             for kind,render in (("count",lambda x:f"{x:.2f}"),("achieved",f))],
          f(t["effects"]["L"]["by_h"][h]),f(t["adjusted_dense"]["means"][h])] for h in range(G)])
    return out


def detail(s):
    z=s["checks"]
    out=summary(s["arms"]["last16"])
    rows=[]
    for k,label in (("time50","50% 所需条数"),("rate50","50% 达标率"),("time70","70% 所需条数"),("rate70","70% 达标率"),
        ("L","三档扣起点"),("dense","十六点扣起点"),("early","8–32 条平均准确率")):
        for code,title in (("long_short","长减短"),("slope","整体斜率"),("early_slope","1–3 斜率"),
                           ("late_slope","3–9 斜率"),("long_middle","长减中"),("nine_three","9 减 3")):
            rows.append([label,title,*[fmt(z[k][code][q],k.startswith("time")) for q in ("interval","by_repeat","crossed")]])
    rows.append(["旧任务变化","流末减刚学完",*[fmt(z["retention"][q],False) for q in ("interval","by_repeat","crossed")]])
    out+=table(["指标","比较","按领域","按重复","交叉重抽"],rows)
    a,b,c=z["earlier_equal_later"]
    out+=[f"配对 1 和 7、2 和 8、3 和 9 个领域，同一重复中同一目标达到 50% 的截断反馈量在 {a} 次更低、{b} 次相同、{c} 次更高。",""]
    return out


def build():
    data=json.loads((HERE/"recorded/summary.json").read_text())
    out=["# 新顺序复核、原顺序诊断与重抽敏感性","", "[设置](README.md) · [结论](RESULTS.md) · [数值](recorded/summary.json)","",
        "短、中、长历史为先学 1–3、4–6、7–9 个领域。时间差以反馈条数计，负值表示更快。准确率、达标率差以百分点计。斜率按每多一个领域计算。","",
        "## 三十个新顺序种子的主要复核",""]+detail(data)
    out+=["## 新顺序中只把写入规则给空读出",""]+summary(data["arms"]["local"])
    out+=["## 第 107 阶段的十个种子，所有验证请求",""]+detail(data["replication"])
    out+=["## 第 107 阶段的十个种子，每域原来的 60 条请求",""]+summary(data["matched"])
    out+=["下表只比较新求解与当时原生答案的重合，不计算重复独立样本量。",""]
    out+=table(["新领域反馈数","与第 107 阶段原生相同","总次数","比例，%"],
          [[k,a,b,f(a/b)] for k,(a,b) in zip([0,8,32,128],data["identity"],strict=True)])
    out+=["本阶段的实际代号和同一组批的末层重算核对，按两组分别报告。",""]
    out+=table(["组别","相同","次数","相同率，%"],
          [[label,a,b,f(a/b)] for label,(a,b) in zip(["原顺序","新顺序"],np.array(data["native"]).sum(1),strict=True)])
    out+=blocks("主要复核的三点标准和旧任务",data["arms"]["last16"])
    (HERE/"TABLES.md").write_text("\n".join(out))


if __name__=="__main__":
    build()
