import json
import sys
from decimal import Decimal
from pathlib import Path

root = Path(sys.argv[1])
protocol = json.loads(Path(__file__).with_name("protocol.json").read_text())
rows = []
for i, q in enumerate(protocol["queries"], 1):
    expected = "Total: {:.2f}".format(sum(map(Decimal, q["amounts"]), Decimal(0)))
    for arm in protocol["arms"]:
        row = json.loads((root/"queries"/f"q{i}"/arm/"record.json").read_text())
        row.update(expected=expected, correct=(row["answer"] == expected and row["exit"] == 0
                   and not row["changes"] and not row["other_writes"]))
        rows.append(row)
(root/"scores.json").write_text(json.dumps(rows,indent=2)+"\n")
for arm in protocol["arms"]:
    print(arm,sum(r["correct"] for r in rows if r["arm"] == arm),"/",len(protocol["queries"]))
