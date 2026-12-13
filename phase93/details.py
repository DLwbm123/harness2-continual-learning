"""Make paired comparison tables for all stream positions. No thresholds are selected here."""
from pathlib import Path
import json

HERE=Path(__file__).resolve().parent
NAMES={"first":"切换前","switch":"切换后第一条","near":"切换后第 2 至 4 条","steady":"切换后第 5 条起","joint":"全程两版","fine":"全程精确意图"}
LABELS=("冻结","全选","自适应","冻结代号检查","任一检查","两项同时","全局代号检查")


def render():
    s=json.loads((HERE/"recorded"/"summary.json").read_text())
    yield "# 隐藏切换与整组交付的分项结果"
    yield ""
    yield "前六行是各分支的成功率。下表列出全局代号检查相对每个分支的配对差及按意图重抽的 95% 区间，单位为百分点。样本少于两个意图时省略区间。"
    for length,w in s["worlds"].items():
        rows=w["summary"]
        yield ""
        yield "## 几何切段参数 L = "+length
        yield ""
        yield "|位置|次数|"+"|".join(LABELS)+"|"
        yield "|---|"+"---:|"*(len(LABELS)+1)
        for tag,title in NAMES.items():
            d=rows[tag]
            yield f"|{title}|{d['n']}|"+"|".join(f"{100*x/d['n']:.2f}%" for x in d["correct"].values())+"|"
        yield ""
        yield "|相对分支|"+"|".join(NAMES.values())+"|"
        yield "|---|"+"---:|"*len(NAMES)
        for key,name in zip(list(rows["joint"]["correct"])[:-1],LABELS[:-1],strict=True):
            cells=[]
            for tag in NAMES:
                values=rows[tag]["diff"].get("global_check-"+key)
                cells.append("%+.2f [%+.2f, %+.2f]" % tuple(v*100 for v in values) if values else "未计算")
            yield "|"+name+"|"+"|".join(cells)+"|"
        yield ""
        yield "|位置|实际放宽|输出不同|修复|损害|净变化|"
        yield "|---|---:|---:|---:|---:|---:|"
        for tag,title in NAMES.items():
            if tag=="fine":
                continue
            ev=w["events"][tag]
            fix,harm=ev["rescued"],ev["harmed"]
            assert fix-harm==ev["global_check"]-ev["adaptive"]
            yield f"|{title}|{ev['global_alarm']}|{ev['different']}|{fix}|{harm}|{fix-harm:+d}|"


if __name__=="__main__":
    (HERE/"TABLES.md").write_text("\n".join(render())+"\n")
