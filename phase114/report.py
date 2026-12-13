"""Reproduce every summary from released, paired outcome indicators with NumPy only."""
from pathlib import Path
import json
import numpy as np
P=Path(__file__).resolve().parent/"recorded"
ARMS=("Base","H","M","Both","Fixed","Independent","Local","Value","Shift")
K=4000


def load(name,group,split):
    with np.load(P/(name+".npz"),allow_pickle=False) as f:
        a={k:f[k] for k in f.files}
    mask=np.ones(len(a["order"]),dtype=bool)
    if group=="paper":
        mask=(a["order"]==np.arange(3)).all(1)
        assert mask.sum()==8
    part=dict(all=slice(None),development=slice(384),replication=slice(384,None))[split]
    for k,v in a.items():
        a[k]=v[mask]
        if k in ("main","branch","prior"):
            a[k]=a[k][...,part].astype(float)
    return a


def paired(arr,is_dialog):
    # First average over reuses of *the same* service / question across orders and histories.
    assert arr.ndim==3 and np.isfinite(arr).all()
    m=100*arr.mean(0)
    n,k=m.shape
    rng=np.random.default_rng(114431)
    if is_dialog:
        v=m.mean(1)
        means=v[rng.integers(n,size=(K,n))].mean(1)
    else:
        means=np.zeros(K)
        for block in m:
            means+=block[rng.integers(k,size=(K,k))].mean(1)/n
    return [float(m.mean()),*np.quantile(means,[.025,.975]).tolist()]


def item(x):
    return f"{x[0]:+.2f} [{x[1]:+.2f}, {x[2]:+.2f}]"


def summarize(a,dialog,case):
    order=a["order"]
    y=a["main"]
    before,after,end=y[:,:,0],y[:,:,1],y[:,:,2]
    nflow,_,n,k=end.shape
    pos=np.argsort(order,1)
    prev=pos<n-1
    answer={}
    for j,name in enumerate(ARMS):
        bwt=(end[:,j]-after[:,j])*prev[:,:,None]
        # All tasks rotate through the last position equally except in the fixed paper sequence.
        used=prev.any(0)
        bwt=bwt[:,used,:]/prev[:,used].mean(0)[None,:,None]
        change=end[:,7]-end[:,j]
        old=prev[:,:,None]
        delta=paired(change,dialog)
        raw=change.mean((1,2))*100
        row=dict(final=100*end[:,j].mean(),before=100*before[:,j].mean(),after=100*after[:,j].mean(),
                 transfer=100*before[:,j][pos>0].mean(),retention=paired(bwt,dialog),
                 gains=int(((end[:,j]>after[:,j])&old).sum()),losses=int(((end[:,j]<after[:,j])&old).sum()),
                 old_n=int(prev.sum()*k),diff=delta,by_task=(change.mean((0,2))*100).tolist(),
                 by_order=[int((raw>0).sum()),int((raw==0).sum()),int((raw<0).sum())])
        if not dialog:
            blocks=raw.reshape(8,-1).mean(1)
            boot=blocks[np.random.default_rng(114432).integers(8,size=(K,8))].mean(1)
            row["support_interval"]=np.quantile(boot,[.025,.975]).tolist()
        answer[name]=row
    choice=a["action"][:,:,7]
    candidates=a["branch"].mean(3).transpose(0,2,1)
    proxy=a["proxy"]
    utility=proxy+a["forecast"][:,:,None]*np.array([0.,0.,1.,1.])
    assert np.array_equal(utility.argmax(2),choice)
    def pick(m):
        return np.take_along_axis(m,choice[:,:,None],axis=2)[:,:,0]
    real=pick(candidates)
    assert np.allclose(real,after[:,7].mean(-1))
    diff=real-candidates[:,:,3]
    signal=pick(proxy)-proxy[:,:,3]
    fi=np.arange(nflow)[:,None]
    yh=a["prior"].mean(3)
    measured=(yh[:,1]-yh[:,0])[fi,order[:,1:]]
    estimate=a["forecast"][fi,order[:,:-1]]
    settled=a["settled"][fi,order[:,1:]]
    assert np.isfinite(settled).all()
    diag=dict(actions=np.bincount(choice.flatten(),minlength=4).tolist(),
              n=int(choice.size),ties=int(((proxy==proxy.max(2,keepdims=True)).sum(2)>1).sum()),
              forecast_changed=int((choice!=proxy.argmax(2)).sum()),
              proxy_mean=(100*proxy.mean((0,1))).tolist(),
              paired_real=(100*candidates.mean((0,1))).tolist(),
              chosen_proxy=100*pick(proxy).mean(),chosen_real=100*real.mean(),
              chosen_vs_both_proxy=100*signal.mean(),chosen_vs_both_real=100*diff.mean(),
              switch_gain=int((diff>0).sum()),switch_loss=int((diff<0).sum()),
              proxy_won=int((signal>0).sum()),proxy_won_real_lost=int(((signal>0)&(diff<0)).sum()),
              lag_n=int(measured.size),lag_forecast=100*estimate.mean(),lag_proxy=100*settled.mean(),
              lag_actual=100*measured.mean(),lag_mse=float(np.mean((estimate-measured)**2)),
              constant_zero_mse=float(np.mean(measured**2)),
              selected_by_action=[dict(n=int((choice==j).sum()),
                 contrast=100*diff[choice==j].mean() if (choice==j).any() else None,
                 proxy=100*signal[choice==j].mean() if (choice==j).any() else None)
                 for j in range(4)])
    print(case, *[round(answer[x]["final"],2) for x in ARMS], "V-B",item(answer["Both"]["diff"]),
          "V-L",item(answer["Local"]["diff"]),"V-I",item(answer["Independent"]["diff"]),
          "BWT",item(answer["Value"]["retention"]))
    return dict(flows=nflow,tasks=n,per_task=k,arms=answer,diagnosis=diag)


def main():
    data={}
    for r in range(2):
        key="dialog"+str(r)
        data[key]=summarize(load(key,"all","all"),True,key)
    for name,group in (("core","paper"),("core","all"),("four","all")):
        for split in ("development","replication"):
            key=(group if name=="core" else name)+"_"+split
            data[key]=summarize(load(name,group,split),False,key)
    if (P/"balanced4.npz").exists():
        for n,group in ((3,"paper"),(3,"all"),(4,"all")):
            a,b=(load(mode+str(n),group,"all") for mode in ["single","balanced"])
            assert np.array_equal(a["order"],b["order"]) and np.array_equal(a["main"][:,:5],b["main"][:,:5])
            key=f"correction{n}_{group}"
            data[key]=dict(single=summarize(a,False,key+" single"),
                           balanced=summarize(b,False,key+" balanced"),
                           effect=paired(b["main"][:,7,2]-a["main"][:,7,2],False))
            diff=(b["main"][:,7,2]-a["main"][:,7,2]).mean((1,2))*100
            blocks=diff.reshape(8,-1).mean(1)
            boot=blocks[np.random.default_rng(114432).integers(8,size=(K,8))].mean(1)
            data[key]["history_diff"]=blocks.tolist()
            data[key]["history_interval"]=np.quantile(boot,[.025,.975]).tolist()
            data[key]["changed_actions"]=int((a["action"][:,:,7]!=b["action"][:,:,7]).sum())
            print("changed review",item(data[key]["effect"]))
    (P/"summary.json").write_text(json.dumps(data,ensure_ascii=False,indent=2,allow_nan=False)+"\n")
    return data


if __name__=="__main__":
    main()
