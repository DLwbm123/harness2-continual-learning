"""Render the full numerical report. Rerun analyze.py first."""
from pathlib import Path
import json
from arms import ARMS

HERE=Path(__file__).resolve().parent
P=HERE/"recorded"
d=json.loads((P/"summary.json").read_text())
a=json.loads((P/"candidates.json").read_text())
h=json.loads((P/"diagnosis.json").read_text())
out=["# 同一批经验，两种写入方式的逐项结果","",
     "[结论](RESULTS.md) · [计算说明](REPLAY.md) · [运行前登记](README.md)","",
     "N 表示无 GT。S 给历史候选和探测提供训练真值。G 还在适应时混入一半训练真值。0 为主组，1 为复核组。两组平均按未舍入值计算。绝对值为整段正确率百分数，差值用百分点。",""]
modes=[(m+c,d[c][m]) for m in "NSG" for c in "01"]
names=["普通学习","纠错样本","直接更新","上一版软目标","回放原位置","直接更新去投影","纠错随机 0","纠错随机 1",
       "更新随机 0","更新随机 1","单次纠错","单次更新","纠错随机平均","更新随机平均"]
routes=(("pairs","纠错样本"),("step","直接更新"))


def f(x):
    return f"{x:+.3f}".replace("-","−") if abs(x)>=.0005 else "0.000"


def rng(bounds):
    return "["+", ".join(map(f,bounds))+"]"


def row(*values):
    out.append("|"+"|".join(map(str,values))+"|")


def section(title,note,*columns):
    out.extend(["## "+title,"",note,""])
    row(*columns)
    row("---",*(["---:"]*(len(columns)-1)))


def end():
    out.append("")


section("主检验与区间","五项新留出，每组 185 段。按任务和固定任务内按段分别配对重抽 4,000 次。97.5% 为每种方法的加宽区间。顺序按升、平、降列出，不作为独立样本。",
        "分组","路线","普通","干预","差","任务 95%","任务 97.5%","任务内按段 95%","顺序胜平负")
for label,g in modes:
    q=g["fresh"]
    for arm,name in routes:
        r=q[arm]["base"]
        row(label,name,f"{q['scores']['base']:.3f}",f"{q['scores'][arm]:.3f}",f(r["mean"]),
            rng(r["ci"]),rng(r["ci975"]),rng(r["within"]),"/".join(map(str,r["win_tie_loss"])))
end()
for key,title,note in (("fresh","370 段新留出的最终正确率","五项各自等权。"),
                       ("matched","448 段旧题的最终正确率","与上轮相同的八项评分对话，已使用过。"),
                       ("post","448 段旧题的即时正确率","在各项刚学完时分别评测，第 1 至 4 项尚无干预。")):
    section(title,note,"分支",*(k for k,_ in modes))
    for arm,name in zip((*ARMS,"pairs_random","step_random"),names):
        row(name,*(f"{g[key]['scores'][arm]:.3f}" for _,g in modes))
    end()
section("新留出相对对照","每列为左侧路线减对应对照。随机分支沿用两套与 R/P 入选数相同的抽样，实际能找到可用位置的数量可能不同。专属对照在纠错样本处为回放原位置，在直接更新处为去投影。",
        "分组","路线","相对普通","相对随机","相对随机 95%","相对软目标","相对专属对照")
for label,g in modes:
    for arm,name in routes:
        q=g["fresh"][arm]
        rand=q[arm+"_random"]
        row(label,name,f(q["base"]["mean"]),f(rand["mean"]),rng(rand["ci"]),f(q["soft"]["mean"]),
            f(q["replay" if arm=="pairs" else "unprojected"]["mean"]))
end()
section("新留出任务差值","前两项是两种活动服务的查找活动操作，接着是查活动日期、查单程航班和查往返航班。微平均直接按对话计，去单程为排除该小样本任务后的四项等权均值。后两列为敏感性分析。",
        "分组","路线","活动一 64","活动二 64","日期 16","单程 9","往返 32","微平均","去单程")
for label,g in modes:
    for arm,name in routes:
        b=g["fresh"][arm]["base"]
        row(label,name,*map(f,b["tasks"]),f(b["micro"]),f(b["leave_task_out"][3]))
end()
section("单次写入及保持","只在第 5 项干预一次，比较第 5 项刚学完、第 6 项尚未学、第 5 项经历三次后续学习、最终新留出。末两列改用完整四次干预机会，比较旧题前七项最终得分以及最终减即时的变化相对普通学习的差。保持变化为正表示相对更有利。",
        "分组","路线","刚学完","下一项学前","三项之后","新留出","前七项终点差","前七项保持差")
for label,g in modes:
    for arm,name in routes:
        x=g["single"][arm]
        row(label,name,*(f(x[k]["mean"]) for k in ("post","next","after3","fresh")),
            f(g["old"][arm+"_final"]["mean"]),f(g["old"][arm+"_gain"]["mean"]))
end()
section("经验和模型的分歧","入选、可用及有效统计对每条顺序累加。有效要求位置未过首次给值，且纠错目标与真实事件一致。冲突指普通读出和经验判断不同。去重按历史对话、字段和轮次合并。最后两列分别记录纠错样本与直接更新。",
        "分组","入选","可用","有效","有效冲突 / 全冲突","去重有效冲突 / 全冲突","终点权重改变顺序数","终点平均权重差范数")
for label,g in modes:
    t=g["exposure"]
    b=a[label][0]
    assert t["totals"][0][1:]==[b["used"],b["conflict"]]
    row(label,*t["totals"][0][:2],b["valid"],f'{b["valid_conflict"]} / {b["conflict"]}',
        f'{b["distinct_valid_conflict"]} / {b["distinct_conflict"]}'," / ".join(map(str,t["changed"])),
        " / ".join(f"{v:.3f}" for v in t["mean_norm"]))
end()
section("新留出改对与改错","前两列为对话与顺序组合数。去重后先对同段对话汇总 64 种顺序，净改对和净改错仅统计净变化不为零的对话。提前与延迟按字段首次给值的时刻判断，延迟含未检出，按每条顺序计。",
        "分组","路线","改对","改错","变化对话数","净改对","净改错","提前字段","延迟字段","首轮误报率")
for label,g in modes:
    for arm,name in (("base","普通学习"),*routes,("unprojected","去投影")):
        q=h[label]["rates"][arm]
        if arm in ("base","unprojected"):
            values=["—"]*5
        else:
            b=g["fresh"][arm]["base"]
            values=[*b["fixed_lost"],b["distinct_changed"],*b["distinct_up_down"]]
            assert values==[sum(x[k] for x in h[label][arm]) for k in ("fixed","lost","changed","up","down")]
        row(label,name,*values,f'{q["early_per_order"]:.2f}',f'{q["late_or_missed_per_order"]:.2f}',
            f'{q["first_false_positive_rate"]:.2f}%')
end()
out.extend(["[全部配对统计](recorded/summary.json) · [训练位置核查](recorded/candidates.json) · [留出误差](recorded/diagnosis.json) · [数据授权](recorded/NOTICE.md)"])
(HERE/"TABLES.md").write_text("\n".join(out)+"\n")
