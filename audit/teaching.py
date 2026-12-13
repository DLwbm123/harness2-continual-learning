"""Which materials were withheld, and where did the next-step effect appear?"""
from collections import Counter,defaultdict
from pathlib import Path
from functools import lru_cache
import sys
import json

HERE=Path(__file__).resolve().parent
ROOT=HERE.parent
sys.path.insert(1,str(ROOT/"phase94"))
from plan94 import world,WORLDS
from material94 import tables,DOMAIN,labels
from tables94 import table,TITLES

ROUTE=lru_cache(None)(tables)
NAMES=("银行","信用卡","餐饮","家居","出行通勤","旅行","实用工具","工作","闲聊","元对话")


def summarize(stage):
    path=ROOT/f"phase{stage}"/"recorded"
    data=json.loads((path/"summary.json").read_text())
    offset=8 if data["cost"]["native"] else 6
    gold={w:labels(w) for w in WORLDS}
    purchase=defaultdict(Counter)
    queried=Counter()
    skipped=Counter()
    groups={w:defaultdict(Counter) for w in WORLDS}
    incidents={w:defaultdict(Counter) for w in WORLDS}
    examples={}
    with (path/"decisions.jsonl").open() as f:
        for line in f:
            seed,t,i,r,*_=json.loads(line)
            w=world(seed)
            y=gold[w][i]
            a,b=ROUTE(seed)[t:t+2]
            def pair(z):
                return a[z],b[z]
            def good(z):
                return int(pair(z)==pair(y))
            if 1<=t<=5 and r[1] is not None:
                queried[seed,t]+=1
                row=purchase[w]
                row["query"]+=1
                if not r[4]:
                    s,l=r[:2]
                    skipped[seed,t]+=1
                    row["drop"]+=1
                    row["agree"]+=int(s==l)
                    row["disagree"]+=int(s!=l)
                    row["repair"]+=int(good(l)>good(s))
                    row["harm"]+=int(good(l)<good(s))
                    row["tie"]+=int(good(l)==good(s) and s!=l)
            if t<2:
                continue
            u=r[6] if offset==8 else r[0]
            v=r[offset+4]
            win=good(u)-good(v)
            out=groups[w][y if w=="bank" else DOMAIN[y]]
            out.update(n=1,win=int(win>0),loss=int(win<0),net=win,
                       fine=int(u==y)-int(v==y),changed=int(u!=v))
            if win:
                incidents[w][i][win]+=1
                if (w,win) not in examples:
                    def word(z):
                        return f"{z}（{a[z]} → {b[z]}）"
                    examples[w,win]=[TITLES[w],"改对" if win>0 else "改错",seed,t,i,
                                     f"{skipped[seed,t-1]} / {queried[seed,t-1]}",word(y),word(u),word(v)]
    out={}
    for w in WORLDS:
        g=groups[w]
        allrows=sum((c["n"] for c in g.values()))
        net=sum(c["net"] for c in g.values())
        pred=data["worlds"][w]["summary"]["teach"]
        assert allrows==pred["n"] and net==pred["correct"]["complete"]-pred["correct"]["adopted"]
        assert sum(c["win"] for c in g.values())==pred["discordant"].get("complete-adopted_win",0)
        assert sum(c["loss"] for c in g.values())==pred["discordant"].get("complete-adopted_loss",0)
        p=purchase[w]
        assert p["drop"]==p["disagree"]+p["agree"]
        assert p["disagree"]==p["repair"]+p["harm"]+p["tie"]
        assert p["drop"]==sum(q["withheld"] for o in data["worlds"][w]["orders"] for q in o["steps"][2:])
        leave=[100*(net-c["net"])/(allrows-c["n"]) for c in g.values()]
        cases=incidents[w]
        up=sum(c["net"]>0 for c in g.values())
        down=sum(c["net"]<0 for c in g.values())
        out[w]=dict(purchase=p,groups=g,net=net,total=allrows,
                    unique=[sum(bool(c[1]) and not c[-1] for c in cases.values()),
                            sum(bool(c[-1]) and not c[1] for c in cases.values()),
                            sum(bool(c[1]) and bool(c[-1]) for c in cases.values())],
                    signs=[up,down,len(g)-up-down],bounds=[min(leave),max(leave)])
    return out,examples


def render(stages):
    lines=["# 没采用的查阅，有多少真的改变了答案","",
           "这是评分后的描述性检查。只撤去上一个批次未采用的全部长材料，两份模型仍用同样的短表示和队列回执更新。下一批均只用短输入。实际推理路径也用同批实际表示上的两份解析读出估计这次写入差，比较时不混用原生词元和解析代号。",
           "","**没有采用**指控制器选择交付短分支，即使两个分支恰好给出相同代号也如此。以下分开列出相同和不同的部分。只有第 1–5 批的查询有后续的一批可供核对。",""]
    results={i:summarize(i) for i in stages}
    first=[]
    more=[]
    for i,(data,_) in results.items():
        for w,r in data.items():
            p=r["purchase"]
            first.append([i,TITLES[w],p["query"],p["drop"],p["agree"],p["disagree"],p["repair"],p["harm"],p["tie"]])
            a,b=r["bounds"]
            more.append([i,TITLES[w],r["total"],r["net"]," / ".join(map(str,r["unique"])),
                         " / ".join(map(str,r["signs"])),f"{a:+.2f} 至 {b:+.2f}"])
    lines+=table(["阶段","环境","全部查阅","未采用","代号相同","代号不同","强制换长会改对","会改错","不同但得分不变"],first)
    lines+=["最后三列只看未采用且代号不同的项，用离线两版队列评分。控制器在决定采用哪一方时看不到这样的评分。","",
            "## 下一批的改变集中在哪里","",
            "同一个请求可能在不同顺序里有多次变化。按请求编号合并，列出只受益、只受损、两种都出现的请求数。另按银行的 77 个意图或动态环境的 10 个来源领域分组，每次完全去掉一组再算总体差。最后一列是删组后的最小和最大点估计，单位为百分点，不是置信区间。",""]
    lines+=table(["阶段","环境","预测数","净改对","去重后仅赢 / 仅输 / 两者","组净胜 / 负 / 平","去掉任一组后"],more)
    lines+=["按下一批用户的来源领域分开，完整写入减仅写采用的次数如下。来源指受到影响的新问题。不能凭这张表判断之前应该查哪个领域。",""]
    rows=[]
    for g,name in enumerate(NAMES):
        row=[name]
        for i in stages:
            q=results[i][0]["moving"]["groups"][g]
            row.extend([q["win"],q["loss"],q["net"],q["fine"]])
        rows.append(row)
    lines+=table(["领域",*[str(i)+h for i in stages for h in (" 赢"," 输"," 净增"," 精确净增")]],rows)
    lines+=["## 实际成对记录","",
            "下面各取日志顺序中的首个改对与首个改错。代号后括号内是当版和下一版的队列编号。只要两个编号都与参考一致，就得一分。行号是原训练历史的重排前位置，起点为零。",""]
    for i,(data,ex) in results.items():
        lines+=[f"### [第 {i} 阶段](../phase{i}/RESULTS.md)",""]
        lines+=table(["环境","结果","顺序","新批号","行号","上批撤去 / 上批查阅","参考","全写","仅写采用"],
                     [ex[w,x] for w in WORLDS for x in (1,-1) if (w,x) in ex])
    lines+=["相同答案不等于相同的教学表示。一次撤去的是整组未采用材料，重判邻居和伪目标也会随之变化。这里只能归因给整组的可用性，无法据此声称某条错误答案教会了模型。",
            "","[核对程序](teaching.py) · [标签和队列表](../phase94/material94.py) · [数据及许可](../BENCHMARKS.md)"]
    return "\n".join(lines)+"\n"


if __name__=="__main__":
    (HERE/"TEACHING.md").write_text(render((94,95)))
