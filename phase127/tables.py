"""Render the registered endpoints without choosing a favorable baseline or order."""
import json
from pathlib import Path

HERE=Path(__file__).resolve().parent
P=HERE/"recorded"
LABELS=("操作主组","操作复核","历史业务流一","历史业务流二")
ORDER=("N","S","F","G")
NAMES=dict(joint="联合 R + P",retention="只用 R",plasticity="只用 P",raw_joint="联合原始 P",
           persist="多轮保留",delay="延迟筛选",immediate="即时筛选",random="等量随机",
           skip="不额外写入",all="全写入，候选数四倍")
PAIRS=dict(GN="两处提供 GT，G − N",SN="只监督筛选，S − N",FN="只监督拟合，F − N",
           GF="有监督拟合后再监督筛选，G − F",GS="有监督筛选后再监督拟合，G − S",
           interaction="交互项，G − F − S + N")


def cell(x,n=2):
    return (f"{x[0]:+.{n}f} [{x[1]:+.{n}f}, {x[2]:+.{n}f}]").replace("-","−")


def make(groups):
    rows=["# 有标注与无标注的配对对照","","[结论](RESULTS.md) · [预设方案](README.md) · [数值复算](REPLAY.md)","",
          "N 沿用无 GT，S 只让筛选使用 GT，F 只让拟合使用 GT，G 两处都有 GT。前两组用于主判断，后两组重放历史业务流。正确率用百分比，差值用百分点，方括号给出 95% 区间。先求未舍入差值，再显示到小数点后两位。重复顺序先合并，默认按八项任务重抽。次要比较未作多重校正。",""]
    def table(header,values):
        rows.extend(["|"+"|".join(header)+"|","|---|"+"---:|"*(len(header)-1)])
        rows.extend("|"+"|".join(v)+"|" for v in values)
        rows.append("")

    rows.extend(["## 操作主组和复核组的描述性均值","","两组等权。区间和主判断仍分组报告。",""])
    means={m:sum(g["final"]["values"][m]["joint"][0] for g in groups[:2])/2 for m in ORDER}
    table(["训练条件","两组等权最终正确率","相对 N 的差值"],
          [[m,f"{means[m]:.2f}%",f'{means[m]-means["N"]:+.2f}'] for m in ORDER])

    for idx,(title,g) in enumerate(zip(LABELS,groups)):
        out=g["final"]
        rows.extend([f"## {title}","","### 整条流结束后的正确率",""])
        table(["策略","N","S","F","G","G − N"],
              [[label,*[f'{out["values"][m][k][0]:.2f}%' for m in ORDER],cell(out["effects"][k]["GN"]["ci"])]
               for k,label in NAMES.items()])
        rows.extend(["### 联合策略的监督增益","","按对话的区间以这八个任务固定不变为条件。交互项衡量两处同时使用 GT 比两处单独增益之和多多少。",""])
        table(["增量","按任务配对","固定任务按对话配对","增 / 平 / 降的任务数"],[
            [PAIRS[k],cell(d["ci"]),cell(d["within"]),f'{d["positive_tasks"]} / {8-d["positive_tasks"]-d["negative_tasks"]} / {d["negative_tasks"]}']
            for k,d in out["effects"]["joint"].items()])
        if idx<2:
            names=["活动搜索","购票","活动日期","单程航班","往返航班","餐厅","服务商",("电影","景点")[idx]]
            rows.extend(["### 按操作查看变化","","增量均以各自策略的无 GT 条件为参照。最后一列为固定随机选择时改用 GT 拟合的影响。这项事后分析只解释组间差异。",""])
            pairs=[("joint","SN"),("joint","FN"),("joint","GN"),("random","GN")]
            table(["操作","只监督筛选","只监督拟合","两处有 GT","随机对照的变化"],[
                [name,*[f'{out["effects"][arm][key]["by_task"][t]:+.2f}'.replace("-","−")
                        for arm,key in pairs]] for t,name in enumerate(names)])
        rows.extend(["### 联合策略相对同等监督的对照","","最右列为全 GT 后相对优势的变化，计算为 G 下的策略差减 N 下的策略差。",""])
        table(["联合减对照",*ORDER,"优势变化"],[
            [NAMES[k],*[cell(out["joint_minus"][m][k]["ci"]) for m in ORDER],cell(out["relative_effects"][k]["GN"]["ci"])]
            for k in ("immediate","random","retention","plasticity")])
        rows.extend(["### 旧任务和后续任务","","保持变化只比较前七项的最终分数与刚学完的分数。后两项实验在第六项后冻结额外候选的写入，仍用各项的八条共同适应样本更新，注明其拟合标签来源。",""])
        table(["联合策略","全部任务最终正确率","前七项保持变化","最后两项最终正确率"],[
            [m+("（拟合有 GT）" if m in ("F","G") else "（拟合无 GT）"),
             f'{out["values"][m]["joint"][0]:.2f}%',cell(g["retained"]["values"][m]["joint"]),
             f'{g["unseen"]["values"][m]["joint"][0]:.2f}%'] for m in ORDER])
        rows.extend(["### 经验估值核验","","在各自的联合策略历史下，比较前六条的平均单条贡献与 24 条候选的均匀期望。R 覆盖来源和更早的任务，另列只看来源和排除来源的分解。P 在选择后才到达的下一项上核验。",""])
        lines=[]
        for name,key,arm in (("R 对旧任务","old","retention"),("R 对来源","source",None),
                             ("R 对其余七项","other",None),("P 对新任务适应前","pre","plasticity"),
                             ("P 对新任务学习增量","gain","plasticity"),("P 对新任务适应后","post","plasticity")):
            values=[g["attribution"][m][key][arm]["lift"] if arm else g["localization"][m][key] for m in ORDER]
            lines.append([name,*[cell(v,3) for v in values]])
        table(["相对均匀期望",*ORDER],lines)
    return "\n".join(rows).rstrip()+"\n"


if __name__=="__main__":
    groups=json.loads((P/"summary.json").read_text())["groups"]
    (HERE/"TABLES.md").write_text(make(groups))
