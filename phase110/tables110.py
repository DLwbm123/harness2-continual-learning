from plan110 import *
sys.path.insert(1,str(stage(103)))
from tables103 import NAMES,blocks,basic,table,interval,f
import json
import numpy as np


def build():
    a=json.loads((HERE/"recorded/summary.json").read_text())
    labels={"long":"连续时段","short":"短段","mixed":"打散"}
    NAMES.update({"global":"共享读出",**{"guard_"+k:v+"有保护" for k,v in labels.items()},
                  **{"always_"+k:v+"固定窗口" for k,v in labels.items()}})
    rows=["# 相同的保护规则在三种场景中的结果","","[方案](README.md) · [解读](RESULTS.md) · [数值](recorded/summary.json)","",
          "M 为三点均值，L 为扣零反馈起点后的三点均值。差值单位为百分点。",""]
    rows+=basic(a["arms"])
    rows+=["## 相对参照的三点准确率差",""]
    rows+=table(["情境","参照","全部位置","1–3 个旧域","7–9 个旧域"],
      [[labels[o],name,*[interval(a["cross"][o+"-"+k][x]["interval"]) for x in ("all","short","long")]]
       for o in ORDERS for k,name in (("always","固定窗口"),("joint","共享读出"))])
    rows+=["## 选择局部读出的百分比","","只有当前一个领域时，两类读出相同。",""]
    values=np.asarray(a["ratios"])
    rows+=table(["情境","已学领域数","8 条","32 条","128 条"],
       [[labels[o],h,*map(f,values[h,:,j])] for j,o in enumerate(ORDERS) for h in range(G)])
    for k,v in a["arms"].items():
        rows+=blocks(NAMES[k],v)
    (HERE/"TABLES.md").write_text("\n".join(rows))


if __name__=="__main__":
    build()
