"""After scoring only. Count changes in earlier/later field provision on an anonymous basis."""
import json
import numpy as np
from config import POOLS,NAMES
from review import get,job,OUT,PREV,PUB
from score import answers


def inspect(pool,path,widths):
    tasks=answers(path,"fresh",widths,1,0)[0][0]
    spec=json.loads((path/"inputs.json").read_text())
    summary=[]
    for c in range(2):
        rows=get(OUT/"144"/f"pos{c}.npz",[pool])[pool]
        pred=np.concatenate([get(OUT/str(n)/f"out{c}.npz",[pool])[pool] for n in (144,145)],axis=1)
        raw=np.unpackbits(pred,axis=-1,count=len(rows),bitorder="little")
        record=np.zeros((len(NAMES),4),int)
        changes=[]
        for t,task in enumerate(tasks[:len(POOLS[pool])]):
            fields=spec["specs"][spec["fresh"][t][0]["spec"]]["fields"]
            for d,y in enumerate(task):
                sub=raw[:,:,(rows[:,1]==t)&(rows[:,2]==d)]
                states=np.maximum.accumulate(sub.reshape(len(raw),len(NAMES),*y.shape),axis=2)
                wrong=states!=y
                for i,state in enumerate((False,True)):
                    lost=wrong&~wrong[:,:1]&(y==state)
                    fixed=~wrong&wrong[:,:1]&(y==state)
                    record[:,2*i]+=lost.sum((0,2,3))
                    record[:,2*i+1]+=fixed.sum((0,2,3))
                ok=~wrong.any(axis=(2,3))
                for j in (4,7):
                    different=ok[:,j]!=ok[:,0]
                    if not different.any():
                        continue
                    role_counts={}
                    for u,f in np.ndindex(y.shape):
                        flip=different&(states[:,j,u,f]!=states[:,0,u,f])
                        if flip.any():
                            label=fields[f][0]
                            role_counts[label]=role_counts.get(label,0)+int(flip.sum())
                    changes.append(dict(operation=t,arm=NAMES[j],changed_field_counts=role_counts,
                        gained=int((different&ok[:,j]).sum()),lost=int((different&ok[:,0]).sum())))
        summary.append(dict(changes=changes,errors=record.tolist()))
    return summary


def main():
    job(144)
    job(145)
    assert (PUB/"summary.json").is_file()
    out={k:inspect(k,path,POOLS[k]+(POOLS["extra"] if k=="prior" else ()))
         for k,path in (("new",OUT),("fresh",PREV),("prior",OUT.parent/"phase137"))}
    out["columns"]=["new_early","fixed_early","new_missing","fixed_missing"]
    out["arms"]=list(NAMES)
    (PUB/"diagnostics.json").write_text(json.dumps(out,indent=2)+"\n")


if __name__=="__main__":
    main()
