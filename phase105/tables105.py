from plan105 import HERE, ARMS
from tables103 import table,NAMES,interval,f
import json


def main():
    summary=json.loads((HERE/"recorded/summary.json").read_text())
    out=["# 控制历史总量后的所有方法","",
         "[协议](README.md) · [结果](RESULTS.md) · [完整指标](recorded/summary.json)","",
         "每行均先见 1,152 条不同支持请求。M 是三个预算的均值，L 是 M 减去起点。准确率单位为 %，差值单位为百分点。",""]
    s=summary["arms"]
    out+=table(["方法","L，1 域","L，3 域","L，9 域","L 的 9 减 1","M 的 9 减 1","128 条的 9 减 1"],
            [[NAMES[k],*map(f,a["effects"]["L"]["means"]),
              *[interval(a["effects"][g]["nine_one"]["interval"]) for g in ("L","M","128")]]
             for k,a in s.items()])
    for key,a in s.items():
        out+=["## "+NAMES[key],""]+table(["反馈数","1 域","3 域","9 域","3 减 1","9 减 3","9 减 1"],
            [[metric,*map(f,row["means"]),*[interval(row[v]["interval"]) for v in
                         ("three_one","nine_three","nine_one")]] for metric,row in a["effects"].items()])
    (HERE/"TABLES.md").write_text("\n".join(out))


if __name__=="__main__":
    main()
