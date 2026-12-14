"""Generate public arm, task and horizon tables from the numeric replay."""
from pathlib import Path
import json

HERE=Path(__file__).resolve().parent
data=json.loads((HERE/"recorded/summary.json").read_text())
groups=[data[str(i)] for i in range(2)]
modes={"N":"无 GT","G":"历史 GT 与混合拟合","S":"只有历史反馈用 GT","pure":"拟合只用真实标签"}
names=["主组","复核组"]
cols=["J00","J01","J10","J11"]
def num(a):
    return f"{a:+.2f}".replace("-","−") if abs(a)>=.005 else "0.00"

def ci(d,k="ci"):
    v,lo,hi=d[k]
    return f"{num(v)} [{num(lo)}, {num(hi)}]"

def join(rows):
    return "|"+ "|".join(map(str,rows))+"|"

out=["# 四分支的核对表","",
     "[结论](RESULTS.md) · [事前方案](README.md) · [数值复算](REPLAY.md) · [原始统计](recorded/summary.json)","",
     "所有差值以百分点计。方括号内为按八项任务配对重抽的 95% 区间，另行注明的对话区间在固定任务内重抽。主检验为无 GT 的 J10 减 J00。其他检验供诊断，未对多重比较作校正。","",
     "## 学完整条流后的整段正确率","",
     "第一位表示训练时调用，第二位表示答题时调用。每组包含八项操作、每项 32 段独立评分对话。同一段对话在 64 种顺序中反复评价。","",
     "|训练条件|组别|J00|J01|J10|J11|J10 − J00|",
     "|---|---|---:|---:|---:|---:|---:|"]
for m,description in modes.items():
    for g,name in zip(groups,names):
        d=g[m]["final"]
        out.append(join([description,name,*[f"{d['values'][k]:.2f}%" for k in cols],ci(d["withdrawn"])]))
out+=["","## 答题侧的作用和交互","",
      "交互为 (J11 − J10) − (J01 − J00)。交互为正也可能来自错误重合或分数接近下界，不能单独说明有增益。","",
      "|条件|组别|只在答题时调用 − 基准|学过后再调用 − 撤掉|两处都用 − 基准|交互|",
      "|---|---|---:|---:|---:|---:|"]
for m in modes:
    for g,name in zip(groups,names):
        d=g[m]["final"]
        out.append(join([m,name,*[ci(d[k]) for k in ("temporary","added_at_test","both","interaction")]]))
out+=["","## 撤掉后的任务差值","",
      "同一任务先合并所有顺序。复核组的活动搜索、购票换了服务版本，末两项换了操作。","",
      "|组别|操作|无 GT|历史 GT 与混合拟合|只有历史反馈用 GT|",
      "|---|---|---:|---:|---:|"]
for i,(g,name) in enumerate(zip(groups,names)):
    tasks=["活动搜索","购票","活动日期","单程航班","往返航班","餐厅搜索"]+([ "服务商搜索","电影搜索"] if not i else ["预订餐厅","预订往返航班"])
    for j,task in enumerate(tasks):
        out.append(join([name,task,*[num(g[m]["final"]["withdrawn"]["tasks"][j]) for m in ("N","G","S")]]))
out+=["","## 顺序与旧任务保持","",
      "升平降分别计数 J10 比 J00 更好、相同、更差的顺序。保持列只看前七项，取最终减刚学完。保持差为 J10 的变化减去 J00 的变化。负值表示 J10 的旧任务表现随学习过程变化得更差。","",
      "|条件|组别|J10 − J00，对话区间|升 / 平 / 降|J00 保持|J10 保持|保持差|",
      "|---|---|---:|---:|---:|---:|---:|"]
for m in modes:
    for g,name in zip(groups,names):
        d=g[m]["final"]["withdrawn"]
        keep=g[m]["old_final_minus_post"]
        out.append(join([m,name,ci(d,"within")," / ".join(map(str,d["orders"])),
                         num(keep["J00"]),num(keep["J10"]),ci(g[m]["retention_difference"])]))
out+=["","## 仅在一个位置教学","",
      "每条流分别干预第 2 到 5 项之一，训练其余任务不调用经验，答题全程关闭。对照来自未干预的同一条流。下一个任务在学习前测。更早任务一栏等权统计所有受教位置与先前位置的配对，受教越晚，可配对的先前任务越多。","",
      "|条件|组别|受教项刚学完|之后三次更新|受教项最终|下一项学习前|更早任务最终|",
      "|---|---|---:|---:|---:|---:|---:|"]
for m in modes:
    for g,name in zip(groups,names):
        d=g[m]["once"]
        out.append(join([m,name,*[ci(d[k]) for k in ("now","after3","end","next_untrained","earlier_tasks_at_end")]]))
out+=["","## 其他历史规则","",
      "下列各项只在学习时调用，给出最终整段正确率。所有情境都用同一个平均偏差的是总体修正。错配项固定置换 16 个情境，不按评测结果选置换。","",
      "|条件|组别|普通复核 J00|全部历史 J10|最近一项|按旧任务收益保留一项|总体修正|错配|",
      "|---|---|---:|---:|---:|---:|---:|---:|"]
for m in modes:
    for g,name in zip(groups,names):
        d=g[m]
        vals=[d["final"]["values"][k] for k in ("J00","J10")]+[d["controls"][k]["mean"] for k in ("recent","retained","global","permuted")]
        out.append(join([m,name,*[f"{x:.2f}%" for x in vals]]))
out+=["","## 新任务拟合目标的变化","",
      "每次都只看第 2 到 8 项，共 64 种顺序。统计每段对话里的每个必填字段，重复计数。总变差等于首次给值分布的绝对差之和的一半。即使最大概率时刻不变，软目标及风险权重也可能改变。","",
      "|条件|组别|字段次数|分布改变|最可能的提供时刻改变|平均总变差|读出变化的平均二范数|",
      "|---|---|---:|---:|---:|---:|---:|"]
for m in modes:
    for g,name in zip(groups,names):
        v=g[m]["teaching"]
        out.append(join([m,name,v["fields"],v["modified"],v["argmax"],f"{v['mean_tv']:.4f}",f"{v['mean_weight_change']:.3f}"]))
(HERE/"TABLES.md").write_text("\n".join(out)+"\n")
