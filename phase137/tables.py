"""Generate all tables from the locked success flags and post hoc aggregate audits."""
from pathlib import Path
import json
from rules import NAMES,TRANSFER

HERE=Path(__file__).resolve().parent
P=HERE/"recorded"
s,j,l=[json.loads((P/(k+".json")).read_text()) for k in ("summary","judgments","local_effect")]
out=["# 冲突仲裁的分组结果","",
     "[研究结论](RESULTS.md) · [复算和资源](REPLAY.md) · [运行前登记](README.md)","",
     "0 是主组，1 是复核组。N 不使用真值。O 只用训练真值裁决与 N 相同的冲突。S 用训练真值做历史判断和探测，G 在 S 基础上再混合 50% 的适应真值。后两者重新沿用上一轮的对应选择。各组面对同样 254 段新对话。370 和 448 段已用题分别按组分开。",""]
modes=[(m+c,s[c][m]) for m in "NOSG" for c in "01"]
names=("普通学习","全部接纳","仲裁","拒绝全部冲突","两种文本一致","只看试写","只写通过的冲突","反向接纳")
judges={"all":"全部接纳","veto":"拒绝全部","prefix":"对话前缀","later":"回看后续","two_text":"两种文本一致",
        "trial":"只看试写","gate":"三票仲裁","reverse":"反向接纳","oracle":"真值裁决"}


def f(x):
    return f"{x:+.3f}".replace("-","−") if abs(x)>=.0005 else "0.000"


def rng(values):
    return "["+", ".join(f(v) for v in values)+"]"


def pct(x):
    return f"{100*x:.1f}%" if x is not None else "—"


def row(*fields):
    out.append("|"+"|".join(str(v) for v in fields)+"|")


def section(title,desc,*cols):
    out.extend(["","## "+title,"",desc,""])
    row(*cols)
    row("---",*(["---:"]*(len(cols)-1)))


section("八项新操作的主要比较","新对话共 184 段。每项等权，绝对值为整段正确率百分数，配对差为百分点。任务区间使用 4,000 次配对重抽。下同。",
        "分组","普通","全接纳","仲裁","比普通","任务 95%","比全接纳","任务 95%")
for label,g in modes:
    q=g["fresh"]
    a,b=q["over"]["base"],q["over"]["all"]
    row(label,*(f'{q["scores"][k]:.3f}' for k in NAMES[:3]),f(a["mean"]),rng(a["ci"]),f(b["mean"]),rng(b["ci"]))
section("区间、改变的对话和任务顺序","净改对和净改错指相同对话先合并顺序，净差非零的对话数。胜平负统计 64 种顺序，不作为独立样本。区间均对应仲裁减去对照。",
        "分组","对照","任务 97.5%","任务内按段 95%","净改对 / 净改错","顺序胜 / 平 / 负")
for label,g in modes:
    for k,title in zip(("base","all","veto"),("普通","全接纳","拒绝全部冲突")):
        a=g["fresh"]["over"][k]
        row(label,title,rng(a["ci975"]),rng(a["within"])," / ".join(map(str,a["distinct_up_down"])),
            " / ".join(map(str,a["win_tie_loss"])))
section("每项新操作相对普通学习的增量","服务查询一、二是两个版本的 FindProvider。两项酒店操作分别为搜索与预订。样本量在表头给出。",
        "分组",*(f"{name} {n}" for name,n in zip(("服务一","电影","天气","酒店搜索","服务二","租车","餐厅","酒店预订"),TRANSFER)))
for label,g in modes:
    row(label,*map(f,g["fresh"]["over"]["base"]["tasks"]))
section("决策质量","只核查 N 发生冲突的历史训练位置。正确目标要求不晚于真实首次给值且状态正确。按次计时同一位置可以在多个顺序中重复。单票的可靠性只做事后核查，未另外训练两个单票分支。",
        "依据","正确接纳","错误接纳","漏掉正确","正确拒绝","接纳精度","召回","决策准确率")
for name,title in judges.items():
    a=j["combined"]["repeated"][name]
    row(title,*(int(a[k]) for k in ("tp","fp","fn","tn")),*(pct(a[k]) for k in ("precision","recall","correct_action")))
section("按位置等权","同一对话、字段和轮次在冲突时可能被接受若干次。前两列统计至少一次，精度和召回按每个唯一位置在各顺序的接受比例加权。",
        "依据","曾接纳位置","其中无效","接纳精度","召回","决策准确率")
for name,title in judges.items():
    a=j["combined"]["unique"][name]
    row(title,a["support"],a["invalid_support"],*(pct(a[k]) for k in ("precision","recall","correct_action")))
section("训练位置在学完八项后能否答对","用未改写的历史字段重算首次给值事件。只看 107 次仍处于判定范围的冲突，跳过已超过首次给值的 5 次。各列为正确次数，各行存在包含关系，不与留出性能混合。",
        "原历史位置","次数","去重后位置","普通","全部接纳","无 GT 仲裁","真值裁决")
for k,title in (("kept","正确且被接纳"),("missed","正确但被拒绝"),("valid","经验正确合计"),
                ("invalid","经验方向错误"),("in_risk","合计")):
    a=l["both_"+k]
    row(title,a["n"],a["distinct"],*a["correct"])
section("写入情况","纠错按对计，每对共一单位权重。冲突数为全部接纳减拒绝全部冲突。权重变化相对同监督普通学习，范数按顺序取平均。",
        "分组","可用对数","冲突","接纳冲突","最终写入对数","权重变化顺序数","平均权重差范数")
for label,g in modes:
    a=g["use"]
    z=a["total"]
    row(label,z[1],z[1]-z[3],z[6],z[2],a["changed"][2],f'{a["mean_norm"][2]:.4f}')
for k,title,note in (("fresh","184 段新操作","主检验，八项等权。"),
                     ("extra","70 段已学操作的新题","Events_2.FindEvents，只有一项。"),
                     ("same","370 段上轮旧题","五项，曾用于评测。"),
                     ("final","448 段更早旧题","八项，全部学完后评分。"),
                     ("post","448 段旧题的即时正确率","每项刚学完时评分。"),
                     ("retention","前七项的保持变化","前七项最终减即时，单位为百分点，正数表示后续学习后更好。")):
    section(title,note+" O 的仲裁与反向选择使用训练真值，文本与试写分支继续使用原始票。","方法",*(label for label,g in modes))
    for name,title in zip(NAMES,names):
        row(title,*(f'{g[k]["scores"][name]:.3f}' for label,g in modes))
section("单项新题与旧题的对照","仲裁相对本行的普通学习与全接纳。单项只按对话配对重抽，旧题按任务重抽，区间均为 95%。",
        "分组","题目","比普通","区间","比全接纳","区间")
for label,g in modes:
    for k,title in (("extra","新 70"),("same","旧 370"),("final","旧 448"),("retention","前七项保持")):
        a,b=g[k]["over"]["base"],g[k]["over"]["all"]
        col="within" if k=="extra" else "ci"
        row(label,title,f(a["mean"]),rng(a[col]),f(b["mean"]),rng(b[col]))
section("事后敏感性核查","六段酒店预订的目的地在最后状态与服务调用中都缺失。主结果保留原状态，以下另外列出排除这六段后的八项等权得分。",
        "分组","普通","全接纳","仲裁","比普通","比全接纳")
for label,g in modes:
    a=j["sensitivity"][label]
    row(label,*(f"{v:.3f}" for v in a[:3]),f(a[2]-a[0]),f(a[2]-a[1]))
out.extend(["","[配对结果](recorded/summary.json) · [冲突判断](recorded/judgments.json) · [原位置诊断](recorded/local_effect.json) · [数据授权](recorded/NOTICE.md)"])
(HERE/"TABLES.md").write_text("\n".join(out)+"\n")
