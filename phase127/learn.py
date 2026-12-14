"""Run the unmodified phase 125 policy with supervision switched independently at two interfaces."""
import importlib.util
import json
from pathlib import Path
import sys
import time

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
LOCAL = (ROOT/"phase125").is_dir()
SOURCE = ROOT / ("phase125" if LOCAL else "trial126")
sys.path.insert(0, str(SOURCE))
spec = importlib.util.spec_from_file_location("reference", SOURCE / ("learn.py" if LOCAL else "experiment.py"))
base = importlib.util.module_from_spec(spec)
spec.loader.exec_module(base)
paired = base.paired


class Dense:
    """Use phase 125's per-dialogue Brier function with all available state indicators."""
    def __init__(self, sparse, target):
        self.p, self.index, self.case = sparse.p, sparse.index, sparse.case
        self.y = target
        valid = self.index < len(target)
        # The old kernel uses call as the positive target and request as a covered negative.
        self.call = np.r_[target,False][self.index]
        self.request = valid & ~self.call
        assert int((self.call | self.request).sum()) == len(target)

    def score(self, preds):
        # Independent check in chronological flat-row order, without padded fields.
        survival = np.ones((len(self.index),preds.shape[1]))
        losses = np.zeros((self.p.n, preds.shape[1]))
        for j, (case, link) in enumerate(zip(self.p.cases, self.p.back)):
            survival[link] *= 1.-np.clip(preds[j],0.,1.)
            losses[case] += (1.-survival[link]-self.y[j])**2
        return -np.mean(losses/np.bincount(self.p.cases)[:,None],axis=0,keepdims=True)


class Signals:
    def __init__(self, mode, pool, folder):
        self.roles = {}
        self.seen = set()
        self.audit = []
        for role, enabled, lo, hi in (("fit", mode in ("F","G"),0,32),
                                      ("probe", mode in ("S","G"),32,48)):
            if not enabled:
                continue
            self.roles[role] = {}
            for h in (0,1):
                with np.load(folder/f"{role}{pool*2+h}.npz",allow_pickle=False) as f:
                    assert set(f.files)=={"rows","state"}
                    x,y = f["rows"],f["state"]
                assert x.shape == (len(y),6) and y.dtype == bool
                assert (x[:,0]==h).all() and x[:,2].min()==lo and x[:,2].max()==hi-1
                assert set(x[:,1])==set(range(8))
                for t in range(8):
                    use = x[:,1] == t
                    self.roles[role][h,t] = (x[use], y[use])

    def label(self, role, rr):
        key = tuple(map(int,rr[0,:2]))
        x,y = self.roles[role][key]
        assert np.array_equal(x,rr[:,:6]) and (role,key) not in self.seen
        self.seen.add((role,key))
        return key,y

    def DialogPacket(self, idx, rows, *args):
        p = paired.DialogPacket(idx,rows,*args)
        if p.n==32 and "fit" in self.roles:
            key,y = self.label("fit",rows[idx])
            first = np.full(len(p.links), 8, dtype=int)
            np.minimum.at(first,p.back,np.where(y,p.turn,8))
            hit = p.turn==first[p.back]
            risk = p.turn<=first[p.back]
            mass = (p.risk*p.targets[:,0]).cpu().numpy()
            pm = np.zeros((len(first),9))
            pm[p.back,p.turn] = mass
            assert np.allclose(pm.sum(1),1.)
            self.audit.append(dict(role="fit",group=key[0],task=key[1],fields=len(first),
                                   agree=int((pm.argmax(1)==first).sum()),rows=len(y),active=int(risk.sum())))
            p.risk = torch.as_tensor(risk,device=p.x.device,dtype=p.x.dtype)
            p.targets = torch.as_tensor(hit[:,None],device=p.x.device,dtype=p.x.dtype)
            assert (hit<=risk).all() and hit.sum()==(first<8).sum()
        return p

    def Evidence(self,p,rr,ask):
        sparse = paired.Evidence(p,rr,ask)
        if "probe" not in self.roles:
            return sparse
        key,y = self.label("probe",rr)
        target = np.r_[y,False][sparse.index]
        obs = sparse.call | sparse.request
        self.audit.append(dict(role="probe",group=key[0],task=key[1],observed=int(obs.sum()),
                               rows=len(y),agree=int(((target==sparse.call)&obs).sum())))
        return Dense(sparse,y)


@torch.no_grad()
def main():
    assert torch.cuda.device_count()==1 and not (HERE/"complete.json").exists()
    assert not any((HERE/f).exists() for f in ("inputs.json","local_ids.json","answers.json","labels.json"))
    start = time.monotonic()
    meta = dict(device=torch.cuda.get_device_name(),arms=base.ARMS,parts=[], sanity=[], max_diff=0.,
                calls=[0,0,0],signals=[],times=[])
    for pool, (stage,n) in enumerate(((125,32),(123,48))):
        folder = ROOT / ("runs" if LOCAL else ".") / (f"phase{stage}" if LOCAL else f"trial{stage}")
        assert (folder/"exit1").read_text().strip()=="0"
        for mode in ("N","G","S","F"):
            signals = Signals(mode,pool,HERE)
            pairs = base.load_packets(folder,"cuda",signals,n)
            assert len(signals.seen)==16*len(signals.roles)
            if mode=="G":
                meta["signals"].append(signals.audit)
            for h,tasks in enumerate(pairs):
                c = 2*pool+h
                pos = np.concatenate([t[4] for t in tasks])
                if mode=="N":
                    np.savez_compressed(HERE/f"positions{c}.npz",pos=pos)
                else:
                    with np.load(HERE/f"positions{c}.npz",allow_pickle=False) as f:
                        assert np.array_equal(pos,f["pos"])
                for j,order in enumerate(base.orders()):
                    out,error,calls = base.flow(tasks,order,c,j)
                    meta["max_diff"] = max(meta["max_diff"],error)
                    meta["calls"] = [a+b for a,b in zip(meta["calls"],calls)]
                    path = HERE/f"{mode}{c}_{j:02}.npz"
                    np.savez_compressed(path,**out)
                    if mode=="N":
                        meta["sanity"].append(path.name)
                        break
                    meta["parts"].append(path.name)
                    if j==0 or (j+1)%8==0:
                        print("done",mode,c,j+1,round(time.monotonic()-start,2),flush=True)
                meta["times"].append([mode,c,time.monotonic()-start])
            del pairs
    assert len(set(meta["parts"]))==768 and len(set(meta["sanity"]))==4
    meta.update(peak=torch.cuda.max_memory_allocated(),seconds=time.monotonic()-start)
    (HERE/"complete.json").write_text(json.dumps(meta,indent=2)+"\n")


if __name__=="__main__":
    main()
