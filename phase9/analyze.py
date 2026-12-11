"""Compute paired calibration across both presentations of each case."""
import json
import sys
from collections import Counter
from pathlib import Path

def main(root):
    report={}
    for kind,n in (("action",20),("direction",30)):
        for interface in ("symbol","content"):
            c=Counter()
            directions=Counter()
            outputs=Counter()
            for i in range(n):
                pair=[json.loads((root/kind/f"{i}-{v}-{interface}.json").read_text()) for v in (0,1)]
                ok=all(r["correct"] for r in pair)
                c["both_correct"]+=ok
                c["consistent_valid"]+=all(r["valid"] for r in pair) and pair[0]["answer"]==pair[1]["answer"]
                c["cases"]+=1
                if kind=="direction": directions[pair[0]["expected"]]+=ok
                for r in pair:
                    c["correct"]+=r["correct"];c["valid"]+=r["valid"];c["requests"]+=1
                    outputs[r["reply"] if interface=="symbol" else json.dumps(r["answer"])]+=1
                    for k in ("prompt_tokens","completion_tokens"):c[k]+=r["usage"][k]
            report[f"{kind}_{interface}"]=dict(metrics=c,by_direction=directions,output_counts=outputs)
    print(json.dumps(report,indent=2))

if __name__=="__main__":main(Path(sys.argv[1]))
