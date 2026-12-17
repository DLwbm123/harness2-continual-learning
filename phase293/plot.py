"""Plot absolute task success and discrete changes on matched IDs."""
import json
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
from matplotlib import pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parent
STATES = ("raw", "seed", "vanilla", "protected")
NAMES = ["Base", "Simple seed", "Vanilla", "CPE-style"]
PALETTE = ["#98A3B4","#38527D","#B86336","#087E72"]


def plot(stats):
    plt.rcParams.update({"font.family":"DejaVu Sans", "axes.spines.top":False,
                         "axes.spines.right":False,"axes.spines.bottom":False,
                         "axes.spines.left":False, "text.color":"#15283C",
                         "xtick.color":"#43566A","ytick.color":"#43566A"})
    fig = plt.figure(figsize=(12,6.7),dpi=180,facecolor="white")
    fig.text(.05,.93,"Retail  /  Simple to Complex",fontsize=20,weight="bold")
    fig.text(.05,.885,"One local 30B model    ·    Same request IDs    ·    One rollout per workflow and ID",
             fontsize=11,color="#4A6176")
    for i, label in enumerate(NAMES):
        fig.text(.05+i*.182,.817,"■",color=PALETTE[i],fontsize=14)
        fig.text(.071+i*.182,.819,label,fontsize=11)
    for idx, key in enumerate(("simple","complex")):
        left=.052+.479*idx
        scores=stats[key]["primary"]["scores"]
        n=scores["seed"]["n"]
        title="All simple requests" if key=="simple" else "Held-out complex requests"
        fig.text(left,.733,f"{title}   /   n = {n}",fontsize=13,weight="bold")
        ax=fig.add_axes([left+.024,.405,.387,.265])
        ax.set_ylim(0,66)
        ax.set_yticks([0,20,40,60], labels=["0","20","40","60%"])
        ax.yaxis.grid(color="#E4E9EF")
        ax.set_axisbelow(True)
        ax.tick_params(axis="both",length=0,labelsize=9)
        vals=[scores[k]["percent"] for k in STATES]
        ax.bar(np.arange(4),vals,color=PALETTE,width=.59)
        ax.set_xticks(np.arange(4),labels=NAMES)
        for x,(s,v) in enumerate(zip(STATES,vals)):
            ax.text(x,v+2.5,f"{v:.1f}%",fontsize=10,weight="bold",ha="center")
        fig.text(left,.315,"Changes vs. simple seed",fontsize=10,weight="bold")
        for j,h in enumerate(["Gained","Lost","Net"]):
            fig.text(left+.21+.085*j,.315,h,ha="center",fontsize=10,weight="bold")
        for row,k in enumerate(("vanilla","protected")):
            change=stats[key]["primary"]["shifts"]["seed_to_"+k]
            y=.257-.055*row
            fig.text(left,y,NAMES[2+row],color=PALETTE[row+2],fontsize=11,weight="bold")
            values=[str(change["wrong_to_right"]),str(change["right_to_wrong"]),
                    f'{change["delta_pp"]:+.1f} pp']
            for j,v in enumerate(values):
                fig.text(left+.21+.085*j,y,v,ha="center",fontsize=11)
    fig.text(.05,.106,"Net = final success minus seed success. A drop on simple requests is forgetting.",fontsize=10)
    fig.text(.05,.066,"Simple includes development requests. Official test includes 12 simple and 28 complex requests. "
             "Local workload labels and simulator.",fontsize=9.5,color="#4A6176")
    fig.savefig(ROOT/"retail.png",facecolor="white")
    plt.close(fig)


if __name__=="__main__":
    plot(json.loads((ROOT/"recorded/summary.json").read_text()))
