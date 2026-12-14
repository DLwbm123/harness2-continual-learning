"""Readable tables from the public paired replay and read-only failure audit."""
import json
from pathlib import Path

HERE=Path(__file__).resolve().parent
P=HERE/"recorded"
a=json.loads((P/"summary.json").read_text())
d=json.loads((P/"diagnosis.json").read_text())
groups=[a["0"],a["1"]]
modes=("N","S","G")
arms={"base":"普通学习","direct":"全部历史直接教学","lagged_raw":"延迟，不筛选",
      "rank_raw":"延迟，原始规则按 R/P 取前二","lagged_safe":"延迟，只用有依据的位置",
      "rank_safe":"过滤后按 R/P 取前二","joint":"过滤与 R/P 双门槛","only_R":"只按 R 选",
      "only_P":"只按 P 选","random":"同数量随机，两次均值","row_rank":"按旧版加入样本估值后用于教学",
      "once":"只教第 5 项"}
names=["主组","复核组"]
def row(vals):
    return "|"+"|".join(str(v) for v in vals)+"|"

def num(v):
    return f"{v:+.2f}".replace("-","−") if abs(v)>=.005 else "0.00"

def ci(z,key="ci"):
    v,l,h=z[key]
    return f"{num(v)} [{num(l)}, {num(h)}]"

out=["# 筛选与教学的完整对照","",
     "[结论](RESULTS.md) · [事前方案](README.md) · [复算](REPLAY.md) · [统计记录](recorded/summary.json)","",
     "N 学习时无 GT。S 在历史候选和探测上用训练侧 GT。G 在 S 的基础上，另用训练侧 GT 占一半的混合拟合。主比较是 N 的过滤与 R/P 双门槛减去普通学习。两组对话不重用，七项操作相同。百分数为八项操作等权的整段正确率，差值以百分点计。方括号内为按任务配对重抽的 95% 区间，另注明的对话区间为每项内部重抽。次要比较只用于诊断。","",
     "## 八项全部学完且答题时撤掉经验","",
     "|方法|N 主组|N 复核组|S 主组|S 复核组|G 主组|G 复核组|",
     "|---|---:|---:|---:|---:|---:|---:|"]
for key,label in arms.items():
    out.append(row([label]+[f"{v[m]['final']['scores'][key]:.2f}%" for m in modes for v in groups]))
out+=["","双门槛只接受 R 非负、P 超过 10⁻⁸ 的候选，每个来源最多两条。延迟方式从第 5 项开始教学，全部历史直接教学从第 2 项开始。S 和 G 在同一时间点的原始与过滤版本相同，因为历史标签已直接提供。","",
      "## 联合教学相对各对照的增量","",
      "|条件|组别|相对普通学习|相对只过滤|相对同数量随机|相对旧版估值|",
      "|---|---|---:|---:|---:|---:|"]
for m in modes:
    for group,name in zip(groups,names):
        b=group[m]["final"]["over"]
        out.append(row([m,name]+[ci(b[k]) for k in ("base","lagged_safe","random","row_rank")]))
out+=["","## 顺序、不同对话和旧任务保持","",
      "升、平、降为联合减普通的顺序计数。修对与改错是同一对话在各顺序上的累计次数，分开列出至少改变一次的不同对话数。各项对话数不同，次数不能直接换算成任务等权差值。保持差为前七项最终减刚学完，联合相对普通的变化。","",
      "|条件|组别|联合减普通，对话区间|升 / 平 / 降|修对 / 改错|不同对话|保持差|","|---|---|---:|---:|---:|---:|---:|"]
for m in modes:
    for g,name in zip(groups,names):
        z=g[m]["final"]["over"]["base"]
        out.append(row([m,name,ci(z,"within")," / ".join(map(str,z["orders"]))," / ".join(map(str,z["fix_loss"])),z["distinct_changed"],ci(g[m]["retention"])]))
out+=["","## 只教第 5 项","",
      "其余任务按普通流程更新。受教项在刚学完和继续三次更新后分别复测。下一项在未学习时测，更早项为前四项最终表现。列出相对普通学习的差。","",
      "|条件|组别|刚学完|后续三次更新|下一项学习前|更早项最终|","|---|---|---:|---:|---:|---:|"]
for m in modes:
    for g,name in zip(groups,names):
        out.append(row([m,name]+[ci(g[m]["single"][k]) for k in ("post","after3","next","previous")]))
out+=["","## 各操作最终增量","",
      "|组别|服务与操作|留出对话|N|S|G|","|---|---|---:|---:|---:|---:|"]
for i,g in enumerate(groups):
    tasks=["活动查询 1","活动查询 2","活动日期 2","单程航班查询","往返航班查询","活动购票 1","活动购票 2",["长途客车查询","单程航班预订"][i]]
    for t,task in enumerate(tasks):
        out.append(row([names[i],task,[32,32,32,32,32,24,24,16][t]]+[num(g[m]["final"]["over"]["base"]["tasks"][t]) for m in modes]))
out+=["","## 筛选与目标变化","",
      "每组共有 64 条顺序，每条流有四次来源筛选，最多选入八条。读出改变以二范数差大于 10⁻⁹ 计。软目标统计第 5 至第 8 项的字段和顺序组合，重复位置计多次。","",
      "|条件|组别|选 0 / 1 / 2 条的次数|每条流平均入选|读出改变的流数|软目标改变 / 总数|最可能时刻修对 / 改错|",
      "|---|---|---:|---:|---:|---:|---:|"]
for m in modes:
    for i,g in enumerate(groups):
        z=g[m]["selection"]
        e=g[m]["exposure"]["joint"]
        q=d[m+str(i)]["quality"]["joint"]
        out.append(row([m,names[i]," / ".join(map(str,z["histogram"])),f"{z['per_flow']:.2f}",z["weights_changed"],f"{e['changed']} / {e['n']}",f"{q['fixed']} / {q['lost']}"]))
out+=["","## 无 GT 的首轮误报","",
      "分母为留出对话首轮实际尚未提供的必填字段。每组按字段和顺序合计。与按任务等权的整段正确率口径不同。","",
      "|方法|主组|复核组|","|---|---:|---:|"]
for key in ("base","direct","lagged_raw","rank_raw","lagged_safe","rank_safe","joint"):
    cells=[]
    for i in range(2):
        q=d["N"+str(i)]["heldout"][key]
        cells.append(f"{100*q['false_positive']/q['absent']:.2f}%")
    out.append(row([arms[key],*cells]))
(HERE/"TABLES.md").write_text("\n".join(out)+"\n")
