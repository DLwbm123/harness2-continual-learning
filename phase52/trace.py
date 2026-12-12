"""Select the first complete record supporting each separate mechanism, and one failure."""
from pathlib import Path
import json
from questions import messages,OPS,one,parse,delivery

HERE=Path(__file__).resolve().parent
NAMES={"flat":"多工具延续对话","isolated":"多工具隔离答复",
       "entry":"单入口延续对话","bound":"单入口隔离答复"}


def ok(row,arm):
    return row["runs"][arm]["number"]==sum(row["truth"])


def detail(r):
    print()
    print(f'批次 `{r["batch"]}`，可用操作 {r["stage"]} 项，用户请求如下。')
    print()
    print("> "+messages(r)[1]["content"])
    print()
    print("。".join(f"`{k}` 对应 {v}" for k,v in r["menu"].items())+"。")
    for mode,parser,name in (("flat",parse,"多工具"),("entry",one,"单入口")):
        assert parser(r,r["calls"][mode])==r["choice"][mode]
        print()
        print(name+"的原始调用如下。")
        print()
        print("```text")
        print(r["calls"][mode])
        print("```")
    print()
    print("|条件|四个布尔值|模型原始回复|交付正确|")
    print("|---|---|---|---|")
    for arm,name in NAMES.items():
        d=r["runs"][arm]
        assert delivery(d["reply"])==d["number"]
        shown="未执行" if d["values"] is None else " ".join(str(int(t)) for t in d["values"])
        answer="未答复" if d["reply"] is None else "`"+json.dumps(d["reply"]).replace("|","&#124;")+"`"
        print(f'|{name}|{shown}|{answer}|{"是" if ok(r,arm) else "否"}|')
    print()
    print("参考布尔值为 "+" ".join(str(int(v)) for v in r["truth"])+f'，正确计数为 {sum(r["truth"])}。')


def main():
    rows=list(map(json.loads,(HERE/"recorded"/"decisions.jsonl").read_text().splitlines()))
    final=[r for r in rows if r["stage"]==3]
    initial={(r["batch"],r["op"]):r for r in rows if r["stage"]==OPS.index(r["op"])+1}
    print("# 哪个步骤改变了旧题的答案")
    print()
    print("只展示按批次次序第一条满足各项条件的记录。四组都用相同的已学判断器。数字后的换行按原字符串转义。"
          "布尔值 1 表示真，0 表示假。见[全体数据](RESULTS.md)。")
    print()
    print("## 扩充工具时出现多次调用，单入口保持正确")
    for r in final:
        p=initial[r["batch"],r["op"]]
        if (p["stage"]<3 and ok(p,"flat") and ok(p,"bound") and
            r["calls"]["flat"].count("<tool_call>")>1 and r["choice"]["entry"]==r["op"] and
            ok(r,"bound") and r["runs"]["bound"]["values"]==r["truth"]):
            detail(p)
            detail(r)
            break
    else:
        print("\n没有完全满足条件的记录。")
    print()
    print("## 单入口选择正确，隔离答复修复了无效格式")
    for r in final:
        if (r["choice"]["entry"]==r["op"] and r["runs"]["entry"]["number"] is None
            and r["runs"]["bound"]["values"]==r["truth"] and ok(r,"bound")):
            detail(r)
            break
    else:
        print("\n没有完全满足条件的记录。")
    print()
    print("## 工具和加总都按要求执行，工具内部判断仍使计数出错")
    for r in final:
        d=r["runs"]["bound"]
        if (r["choice"]["entry"]==r["op"] and d["number"]==sum(d["values"]) and not ok(r,"bound")):
            detail(r)
            break
    else:
        print("\n没有完全满足条件的记录。")


if __name__=="__main__":
    main()
