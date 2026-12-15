import sys, time, json
from pathlib import Path
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE))
from model import Device
import rollout as a

def main():
    db=json.loads((HERE/"inputs.json").read_text())
    gg=json.loads((HERE/"order.json").read_text())
    keys=[k for pair in zip(gg[0],gg[1]) for k in pair]
    m=Device()
    try:
        res=a.run(m,db,keys,label="basic")
        a.dump(HERE,"basic",res)
        gate=a.run(m,db,keys,policy=a.direct,label="decision")
        a.dump(HERE,"decision",gate)
        (HERE/"trace.json").write_text(json.dumps([dict(k=s.key,h=s.history)for s in res]))
        dif=sum(x[5]!=int(x[4]>0) for x in m.gates.values())
        print("agreement",dif,len(m.gates),flush=True)
        (HERE/"complete.json").write_text(json.dumps(dict(stats=dict(m.stats),native=[dif,len(m.gates)],time=time.time())))
    finally:m.finish()
if __name__=="__main__":main()
