"""Select the first published record that meets each declared illustrative condition."""
import json
from pathlib import Path
from questions import OPS,messages,parse,delivery

ROOT=Path(__file__).resolve().parent
LABELS={"frozen":"冻结","shared":"仅共享","soft":"压缩历史","installed":"末次独立增量","active":"正文路由"}


def exact(r,arm):
    return r["runs"][arm]["number"]==sum(r["truth"])


def both(r,a,b):
    return (r["choice"]==r["op"] and r["runs"][a]["values"]==r["truth"]
            and all(r["runs"][k]["number"]==sum(r["runs"][k]["values"]) for k in (a,b))
            and not exact(r,b))


def flags(x):
    if x is None:
        return "未调用"
    return " ".join(str(int(v)) for v in x)


def table(r):
    assert parse(r,r["call"])==r["choice"]
    print()
    print(f'批次 `{r["batch"]}`，安装了 {r["stage"]} 项工具。用户请求如下。')
    print()
    print("> "+messages(r)[1]["content"])
    print()
    names="，".join(f"`{name}` 为 {op}" for name,op in r["menu"].items())
    print(names+"。目标操作为 "+r["op"]+"。模型首轮原文如下。")
    print()
    print("```text")
    print(r["call"].strip())
    print("```")
    print()
    print("|判断器|四项判断|模型独立交付|精确正确|")
    print("|---|---|---:|---|")
    for arm,v in r["runs"].items():
        assert delivery(v["reply"])==v["number"]
        number=v["number"] if v["number"] is not None else "无有效答案"
        print(f'|{LABELS[arm]}|{flags(v["values"])}|{number}|{"是" if exact(r,arm) else "否"}|')
    print()
    print(f'事后参考为 {flags(r["truth"])}，应交付 {sum(r["truth"])}。')


def main():
    rows=list(map(json.loads,(ROOT/"recorded"/"decisions.jsonl").read_text().splitlines()))
    end=[r for r in rows if r["stage"]==3]
    first={(r["batch"],r["op"]):r for r in rows if r["stage"]==1+OPS.index(r["op"])}
    print("# 三项工具的实际交付记录")
    print()
    print("按照固定的批次顺序，每项只展示第一条满足条件的记录。1 和 0 代表真和假。"
          "每次请求在不同判断器之间共用第一次自由调用，各组分别生成最终答案。"
          "示例只解释执行流程，整体比较见[完整结果](RESULTS.md)。")
    for a,b in (("installed","soft"),("soft","installed"),("active","installed")):
        print()
        print(f"## {LABELS[a]}四份全对而{LABELS[b]}交付错误，两组忠实汇总")
        sample=next((r for r in end if both(r,a,b)),None)
        if sample:
            table(sample)
        else:
            print("\n本轮没有符合全部条件的记录。")
    print()
    print("## 末次独立增量在安装新工具前正确，安装后出错")
    for r in end:
        old=first[r["batch"],r["op"]]
        if old["stage"]<3 and exact(old,"installed") and not exact(r,"installed"):
            table(old)
            table(r)
            break
    else:
        print("\n本轮没有符合全部条件的记录。")


if __name__=="__main__":
    main()
