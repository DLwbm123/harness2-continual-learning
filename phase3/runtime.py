"""Versioned harness interpreter, used identically by the evaluator and OpenCode."""
import json
import sys
from decimal import Decimal, ROUND_HALF_UP

def apply(program, request, rows):
    terms = " ".join(request.lower().split())
    op, category, sign = program["default"]
    for rule in program["rules"]:
        if any(all(term in terms for term in clause) for clause in rule["when"]):
            op, category, sign = rule["action"]
            break
    vals = [Decimal(r[program["column"]]) for r in rows if category in ("*", r["status"])]
    vals = [v for v in vals if sign == "any" or (sign == "positive" and v > 0) or (sign == "negative" and v < 0)]
    value = {"sum": lambda:sum(vals), "abs_sum":lambda:sum(map(abs,vals)),
             "count":lambda:len(vals),"max":lambda:max(vals,default=0),
             "mean":lambda:sum(vals)/len(vals) if vals else 0}[op]()
    return format(Decimal(value).quantize(Decimal(".01"),rounding=ROUND_HALF_UP),".2f")

if __name__=="__main__":
    from pathlib import Path
    packet=json.loads(Path("input.json").read_text())
    print("Total: "+apply(json.loads(Path(__file__).with_name("policy.json").read_text()),packet["request"],packet["rows"]))
