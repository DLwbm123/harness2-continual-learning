"""Format the frozen evaluation. This only reads the published aggregate record."""
import json
from pathlib import Path

HERE=Path(__file__).resolve().parent
SCENES={"bank":"BANKING77","domain":"CLINC150 稳定领域","moving":"CLINC150 动态分派"}
NAMES={"frozen":"长目录冻结","vote":"长目录加八邻居","long":"学过的长目录",
       "uniform":"短输入，兼容项均匀","own":"短输入，自行重判","mimic":"短输入，模仿长输出",
       "anchor":"短输入，首次兼容","short":"短输入，跨表修订","fixed":"固定回查 20%",
       "random":"随机回查 20%","paired":"历史决定比例"}
GATES={"unified":"统一交付","replication64":"银行固定回查复验","replication69":"两种 CLINC150 完全撤下复验",
       "teaching":"长视图监督","receipts":"初始目标加入回执","revision":"动态环境允许重判"}
LABELS={"shared":"共同要求","withdraw":"完全撤下","fixed":"固定回查","teaching":"长视图监督",
        "receipt":"加入回执","revision":"重判","over_short":"统一相对不恢复"}


def table(header,rows):
    yield "|"+'|'.join(header)+"|"
    yield "|"+"|".join(["---"]+[":---:"]*(len(header)-1))+"|"
    for row in rows:
        assert len(header)==len(row)
        yield "|"+'|'.join(map(str,row))+"|"
    yield ""


def interval(v):
    return f"{100*v[0]:+.2f} [{100*v[1]:+.2f}, {100*v[2]:+.2f}]"


def pct(m,n):
    return f"{100*m/n:.2f}%"


def mark(x):
    return "不适用" if x is None else "通过" if x else "未过"


def render(d):
    data=d["worlds"]
    cost=d["cost"]
    yield "# 独立留出的完整对照"
    yield ""
    yield "每条请求随固定的七个学习时点一起计分。表中次数包含重复观察，三列没有合并为一套样本。稳定领域主指标为精确意图，其他两列为连续两版都派对。区间为按意图或来源领域成块配对重抽的 95% 区间，差值单位为百分点。"
    yield ""
    yield "## 整组验收"
    yield ""
    yield from table(["判断","结果"],[(title,mark(d["passed"][a])) for a,title in GATES.items()])
    yield "分环境分项如下。共同要求尚未包括相对不恢复的约束，也未包括合计输入小于固定回查。固定回查只在银行、完全撤下只在两个 CLINC150 环境作为复验的主判断。"
    yield ""
    yield from table(["分项",*SCENES.values()],[(title,*(mark(data[w]["passed"][a]) for w in SCENES)) for a,title in LABELS.items()])
    yield "## 各方案的主指标"
    yield ""
    def main(w):
        return data[w]["summary"][data[w]["primary"]]
    def score(w,a):
        row=main(w)
        n=row["n"]
        k=row["correct"][a]
        return f"{k:,} / {n:,}（{pct(k,n)}）"
    yield from table(["部署",*SCENES.values()],[(title,*(score(w,a) for w in SCENES)) for a,title in NAMES.items()])
    yield "## 各项对照的配对差"
    yield ""
    def pair(name):
        a,b=name.split("-")
        return NAMES[a]+" 减 "+NAMES[b]
    yield from table(["前者减后者",*SCENES.values()],[(pair(k),*(interval(main(w)["diff"][k]) for w in SCENES)) for k in main("bank")["diff"]])
    yield "## 三个环境的部署合计"
    yield ""
    def total(a,key):
        return sum(data[w]["usage"][a][key] for w in SCENES)
    yield from table(["部署","前向请求数","输入词元","相对已学长目录","前向秒"],[
        (NAMES[a],f"{total(a,'n'):,}",f"{total(a,'tokens'):,}",pct(total(a,'tokens'),total('long','tokens')),
         f"{total(a,'seconds'):,.2f}") for a in NAMES])
    yield "同样的名单在同一学习状态下可以共用一次调用。以上按各方案单独部署计费，不能把所有行相加作为运行成本。下面每一列 t 代表学完第 t 批历史，每个时点都评估同一批独立问题。比例是历史先决定的预算，实际次数向下取整。"
    yield ""
    for w,title in SCENES.items():
        r=data[w]
        logs=r["by_time"]
        key=r["primary"]
        assert len(logs)==7
        yield "## "+title
        yield ""
        yield from table(["历史进度",*(str(i+1) for i in range(7))],[
            ("历史所定回查率",*(str(x["q"]*5)+"%" for x in logs)),
            ("训练历史数",*(f"{x['n']:,}" for x in cost["training"][w])),
            ("修订目标数",*(f"{x['changed']:,}" for x in cost["training"][w])),
            *((label,*(pct(x[key][a],x["n"]) for x in logs)) for a,label in NAMES.items())])
        yield "全程另列精确意图，末次使用主指标。分派改变和不变的两组按任一时点当时的路由表划分。"
        yield ""
        cols=["fine","final"]+([] if w=="domain" else ["changed","retained"])
        yield from table(["部署","精确意图","最后时点"]+([] if w=="domain" else ["分派改变","保持不变"]),[
            (NAMES[a],*(pct(r["summary"][k]["correct"][a],r["summary"][k]["n"]) for k in cols)) for a in NAMES])
        yield "以短输入跨表修订为起点。改对、改错按主指标计，重排差异指回查的原生代号和同一位置在全部查询时得到的代号不同。"
        yield ""
        yield from table(["回查策略","查询","改对","改错","净增","重排差异"],[
            (NAMES[a],*(f"{i:,}" for i in (x["calls"],x["corrected"],x["lost"],x["corrected"]-x["lost"],x["repack"])))
            for a in ("fixed","random","paired") for x in [{k:r["issues"][a].get(k,0) for k in ("calls","corrected","lost","repack")} ]])
        yield "与八邻居投票的分歧也按主指标计。"
        yield ""
        yield from table(["部署","仅此对","仅投票对","均对","均错"],[
            (NAMES[a],*(f"{v.get(k,0):,}" for k in ("10","01","11","00"))) for a,v in r["overlap"].items()])
        yield from table(["部署","前向次数","输入词元","相对已学长目录","前向秒"],[
            (NAMES[a],f"{v['n']:,}",f"{v['tokens']:,}",pct(v["tokens"],r["usage"]["long"]["tokens"]),f"{v['seconds']:,.2f}")
            for a,v in r["usage"].items()])
        if "sensitivity" in r["summary"]:
            yield "敏感性分析将抽样单位从 10 个领域换为 150 个意图。以下区间不参与验收。"
            yield ""
            yield from table(["前者减后者","按领域","按意图"],[
                (pair(k),interval(main(w)["diff"][k]),interval(v)) for k,v in r["summary"]["sensitivity"]["diff"].items()])
    yield "[预登记](README.md) · [评分结果](recorded/summary.json) · [生成这些表](tables.py) · [复核](../REPRODUCE.md)"


if __name__=="__main__":
    summary=json.loads((HERE/"recorded"/"summary.json").read_text())
    (HERE/"TABLES.md").write_text("\n".join(render(summary))+"\n")
