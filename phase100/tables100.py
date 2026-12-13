"""Display both conditional effects, isolated contributions, and count-matched contrasts."""
from assess import HERE,PAIRS,ARMS
from tables94 import TITLES,table,pct,ci,show,rate
import json

NAMES=dict(all="全部",base="仅采用",agree="采用加一致",differ="采用加分歧",
           equal_agree="采用加等量一致",equal_differ="采用加等量分歧")
CONTRAST=("全部减仅采用","已有一致，再加分歧","已有分歧，再加一致","单加一致",
          "单加分歧","等量分歧减等量一致")


def render(s):
    c=s["cost"]
    lines=["# 第 100 阶段 · 未采用材料的成对写入效果","",
           "所有分支每次都从同一个主模型重新开始。写入后只预测下一批，不继续独立演化。比例为百分数，差值为百分点。方括号为按来源整块配对重抽的双侧 95% 经验区间。",""]
    for w,r in s["worlds"].items():
        d=r["summary"]
        q=r["source"]
        z=d["joint"]
        lines+=["## "+TITLES[w],"",
                f"共 {q['total']:,} 条已购长视图，控制器实际选择采用其中的 {q['base']:,} 条。"
                f"余下的 {q['agree']:,} 条与短预测相同，{q['differ']:,} 条不同。逐批等量抽取后各为 {q['matched']:,} 条。"
                f"各自对随后 {z['n']:,} 条请求进行短预测。",""]
        lines+=table(["写入的长材料","两版都对次数","两版正确率","精确意图率","当前队列正确率"],
                     [[NAMES[a],z["correct"][a],*[rate(d[key],a) for key in ("joint","fine","weak")]] for a in ARMS])
        comparisons=[]
        for label,(a,b) in zip(CONTRAST,PAIRS,strict=True):
            key=a+"-"+b
            comparisons.append([label,show(z,key),*[ci(d[k]["diff"][key]) for k in ("joint","fine","weak")]])
        comparisons.append(["交互项","—",*[ci(d[k]["diff"]["diagonal-off"]) for k in ("joint","fine","weak")]])
        lines+=table(["写入差别","多对 / 少对","两版差","精确差","当前队列差"],comparisons)
        lines+=["交互项为全部加仅采用，再减去两种各单独加入时的成绩。正值表示合用的收益超过两项单独收益之和。",""]
        if w=="moving":
            h=d["intents"]["diff"]
            lines+=["主表用 10 个原始领域分组。若按 150 个细意图分组，已有一致再加分歧为 "+
                    ci(h["all-agree"])+"，已有分歧再加一致为 "+ci(h["all-differ"])+"。",""]
        ordered=[]
        for order in r["orders"]:
            steps=order["steps"]
            def effect(a,b):
                return sum(u["correct"][a]-u["correct"][b] for u in steps[2:])
            ordered.append([order["seed"],*[sum(u["source"][a] for u in steps[1:6]) for a in
                            ("agree","differ","matched")],*[effect(a,b) for a,b in PAIRS[:3]],
                            effect("equal_differ","equal_agree")])
        lines+=table(["顺序","未采用一致","未采用分歧","等量各取","全写净增","有一致再加分歧","有分歧再加一致","等量分歧减一致"],ordered)
    fits=[x for course in c["steps"] for step in course for x in step["cost"].values()]
    lines+=["## 实际计算","",
            f"含共同的历史初始化和更新，实际拟合 {sum(x['shared'] is None for x in fits)} 次。"
            f"历史材料相同而共用结果 {sum(x['shared'] is not None for x in fits)} 次。"
            f"程序记录 {c['seconds']:.1f} 秒，PyTorch 峰值分配 {c['peak']/2**30:.2f} GiB。","",
            "[判据](README.md) · [结论](RESULTS.md) · [统计](recorded/summary.json)"]
    return "\n".join(lines)+"\n"


if __name__=="__main__":
    (HERE/"DETAILS.md").write_text(render(json.loads((HERE/"recorded"/"summary.json").read_text())))
