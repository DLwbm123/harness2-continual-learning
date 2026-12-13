"""Show all native time points, including the unselected ones."""
from plan102 import HERE,stage
from tables101 import blocks,f,diff,interval,table,compact
import json


def build(folder):
    summary=json.loads((folder/"recorded/summary.json").read_text())
    lines=["# 原生输出与矩阵输出逐项对照","","[协议](README.md) · [结论](RESULTS.md) · [数值](recorded/summary.json)",""]
    lines+=table(["评估时点","一致次数","总次数","一致率，%","原生减矩阵，百分点"],
            [[name,i,n,f(i/n),interval(summary["native_minus_matrix"][j]["interval"]) if j<4 else "单列保持"]
            for j,(name,(i,n)) in enumerate(zip(("起点","8 条","32 条","128 条","流末旧任务"),summary["by_step"],strict=True))])
    lines+=["一致按代号相同计，不代表判断正确。间隔在本表取从学完到流末之间的领域数。对一个确定间隔，只包括处于相应位置的旧领域。",""]
    for key,name in (("native","模型原生代号"),("matrix","同请求的矩阵输出")):
        lines+=blocks(name,summary["arms"][key])
    (folder/"TABLES.md").write_text("\n".join(lines))


if __name__=="__main__":
    build(HERE)
