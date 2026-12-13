"""Full contrasts for the matched controls and the independent-rule checks."""
from plan103 import stage
from tables101 import blocks,f,diff,interval,table,compact
import json
import sys

NAMES=dict(both="关系与代号",relations="只传关系",discount="只传旧代号",local="只用当前",
    shift="错配旧代号",shuffle="打乱关系",lock="封存修订",nochange="封存初写",
    credit="原受限修订",first="原初写",learned="校准写法",fixed="固定写法",broken="错配校准",
    name_hard="名称最高项",name_soft="名称软分布",previous="原受限修订",
    new_learned="重置后校准",new_fixed="重置后固定",new_broken="重置后错配")


def basic(out):
    lines=[]
    head=["方法","M 长减短","L 长减短","L 斜率","128 条长减短","旧领域最终减学完"]
    rows=[]
    for k,a in out.items():
        e=a["effects"]
        keep=interval(a["final_minus_first"]["interval"]) if "final_minus_first" in a else "重置"
        rows.append([NAMES[k],interval(e["M"]["long_short"]["interval"]),
                interval(e["L"]["long_short"]["interval"]),interval(e["L"]["slope"]["interval"]),
                interval(e["128"]["long_short"]["interval"]),keep])
    lines+=table(head,rows)
    lines+=["各区段精确意图正确率，单位为 %。",""]
    lines+=table(["方法","已学领域","0 条","8 条","32 条","128 条"],
            [[NAMES[k],label,*map(f,v)] for k,a in out.items()
             for label,v in zip(["0","1–3","4–6","7–9"],compact(a),strict=True)])
    return lines


def build(i):
    folder=stage(i)
    s=json.loads((folder/"recorded/summary.json").read_text())
    lines=["# 全部方法与对照", "", "[协议](README.md) · [结论](RESULTS.md) · [数值](recorded/summary.json)", "",
           "M 为 8、32、128 条精确意图准确率的均值，L 再扣 0 条反馈时的起点。差值和区间的单位为百分点，斜率按每多一个领域计算。每次配对均使用相同的验证问题。",""]
    lines+=basic(s["arms"])
    lines+=["主方案分别减同一流上的各方法。交互项为两条路径的三点均值在长历史上的差值减去短历史上的差值。",""]
    lines+=table(["方法","三个预算平均差","128 条差","历史长度交互"],
        [[NAMES[k.split("-")[1]],*[interval(d[v]["interval"]) for v in ("learn","final","interaction")]] for k,d in s["pairs"].items()])
    if "recipient" in s:
        lines+=["## 只给空受教者转移写入规则",""]
        lines+=basic(s["recipient"])
        lines+=["校准减两种对照，历史长度只改变矩阵系数，不改变当前领域能看到的用户或空受教者的初始预测。",""]
        lines+=table(["对照","学过 1–9 个领域","学过 7–9 个领域"],
            [[NAMES[k],interval(d["all_history"]["interval"]),interval(d["long"]["interval"])]
             for k,d in s["recipient_comparison"].items()])
    for key,a in s["arms"].items():
        lines+=blocks(NAMES[key],a)
    (folder/"TABLES.md").write_text("\n".join(lines))


if __name__=="__main__":
    build(int(sys.argv[1]))
