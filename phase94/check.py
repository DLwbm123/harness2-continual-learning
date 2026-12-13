"""No corpus access. Perturb receipts, check matched updates, and replay both trace layouts."""
from measure94 import analyze
import torch
import torch.nn.functional as F
from plan94 import SIZE,WORLDS,FEW,SEEDS,ACTIVE,ARMS,stream,world
from material94 import generate
from loop94 import Cached,Learner,episode,score,start


class Simulated(Cached):
    def __init__(self,w,native):
        self.native=native
        self.device="cpu"
        n=SIZE[w]
        k=77 if w=="bank" else 150
        self.views={}
        torch.manual_seed(k)
        for role in ("long","short"):
            v=torch.randn(n,k)
            self.views[role]=dict(x=F.normalize(torch.randn(n,17)),v=v,y=v.argmax(1))
        self.parts=[]

    def get(self,tag,ids,pick,weight):
        packet=super().get(tag,ids,pick,weight)
        if self.native:
            self.parts.append(dict(name=tag,n=len(packet["x"]),tokens=2*len(packet["x"]),seconds=.001))
            if weight is not None:
                packet["words"]=score(packet["x"],weight)[0]
        return packet


def simulate(native):
    seeds=FEW if native else SEEDS
    cost=dict(steps=[],seeds=list(seeds),native=native,parts=[],seconds=0.,peak=0)
    gold={w:[i%(77 if w=="bank" else 150) for i in range(SIZE[w])] for w in WORLDS}
    logs=[]
    for seed in seeds:
        w=world(seed)
        source=Simulated(w,native)
        feedback=generate(seed,gold[w])
        steps=episode(source,seed,feedback,logs)
        cost["parts"].extend(source.parts)
        cost["steps"].append(steps)
        if seed==940:
            # Nothing in batch 4, even an auxiliary prediction, can depend on its receipts.
            row=feedback[4]
            row["receipts"]=[(z+1)%11 for z in row["receipts"]]
            changed=[]
            episode(source,seed,feedback,changed)
            a=sum(map(len,stream(seed)[:5]))
            assert logs[:a]==changed[:a] and logs[a:]!=changed[a:]
        # The first B observation is sealed after batch 2.
        for t in (1,2):
            batch=[z for z in logs if z[:2]==[seed,t]]
            assert all(z[3][:6]==z[4][:6]==z[5][:6] for z in batch)
    return logs,cost,gold


def extreme_gate():
    w="bank"
    seed=940
    source=Simulated(w,False)
    feedback=generate(seed,[i%77 for i in range(SIZE[w])])
    items=stream(seed)
    for use in (False,True):
        state=Learner("both",seed)
        cold=start(source,"warm",items[0])
        state.observe(0,cold,feedback[0])
        state.control.gate.weight=lambda: (lambda _:use,{})
        d=state.predict(source,"next",1,items[1])
        event=state.observe(1,d,feedback[1])
        check=event["checkpoints"][-1]
        assert check["fallback"]!=use and check["kept"]==len(d["pick"])*int(use)
        assert torch.equal(state.pending[-1],state.state.short)==use


def main():
    torch.set_num_threads(2)
    SIZE.update(bank=7*161,moving=7*182)
    extreme_gate()
    logs,cost,gold=simulate(False)
    native,real,_=simulate(True)
    a=analyze(logs,cost,False,simulated=gold)
    b=analyze(native,real,True,reference_rows=[r for r in logs if r[0] in FEW],simulated=gold)
    assert b["passed"]["fidelity"]
    for w in WORLDS:
        run=b["worlds"][w]
        assert all(row["n"]==row["agreement"] for row in run["agreement"].values())
        assert a["worlds"][w]["summary"]["grid"]["n"]==4*run["summary"]["solo"]["n"]
    print("synthetic traces checked",len(logs),len(native),len(real["parts"]))


if __name__=="__main__":
    main()
