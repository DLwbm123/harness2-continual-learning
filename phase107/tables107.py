"""Include full-population matrix controls beside the paired native deployment sample."""
from plan107 import *
from tables102 import build as pairs
from paired102 import build as stable
sys.path.insert(1,str(stage(103)))
from tables103 import NAMES,basic,blocks,interval,table
import json

NAMES.update({"last16":"连续时段","global":"共享读出","fixed":"固定写法","broken":"错配校准",
              "short":"短段","mixed":"打散","one":"独立请求"})


def build():
    s=json.loads((HERE/"recorded/summary.json").read_text())
    pairs(HERE)
    stable(HERE,SEEDS)
    p=HERE/"PAIRS.md"
    p.write_text(p.read_text().replace("不同历史的查阅位置可以不同。","不同历史的目标查阅位置相同。")
                 .replace("这是追加的描述性分析","这是预先列出的补充描述"))
    a=s["extra"]
    out=["# 全量验证请求的矩阵对照","", "[复核设置](README.md) · [结论](RESULTS.md) · [原生输出](TABLES.md) · [数值](recorded/summary.json)","",
         "这些对照为矩阵输出。原生输出用同一开发集的配平子样本另行测量。M 为三点均值，L 为其减去起点。差值单位为百分点。",""]
    out+=basic(a["arms"])
    out+=["主方案减去其他条件。不同顺序的差值仅刻画情境敏感性。",""]
    out+=table(["参照","三点平均差","128 条差","平均差的长减短"],
        [[NAMES[k.split("-")[1]],*[interval(v[p]["interval"]) for p in ("learn","final","interaction")]]
          for k,v in a["pairs"].items()])
    out+=["## 给定相同旧请求的实际输出","",
          "实际部署的旧域复测使用与初测相同的组批。下表每条为同一个问题在同一学习顺序中的配对。",""]
    out+=table(["所用读出","答案相同","答案不同"],[[label,*v] for label,v in
       zip(["保持","改变"],a["changed_route_by_changed_answer"],strict=True)])
    for key,t in a["arms"].items():
        out+=blocks(NAMES[key],t)
    (HERE/"CONTROLS.md").write_text("\n".join(out))


if __name__=="__main__":
    build()
