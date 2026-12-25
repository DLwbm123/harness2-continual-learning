"""Past-stage estimates use only public actions and the rule feedback on unassisted samples."""
import numpy as np
import torch

VERBS='go open close take move examine clean heat cool use look inventory help'.split()
VERB={w:i+1 for i,w in enumerate(VERBS)}
SKIP={'to','in','on','in/on','at','under','from','with','the','a','an','some','and','it','them','of'}
WIDTH=10
DIM=WIDTH*(len(VERB)+2)
DISCOUNT=.90

def describe(s):
    """General overlap, repeat, progress and verb attributes. No family ID or solution."""
    features=np.zeros((len(s['menu']),DIM),np.float32)
    seen=set(s['actions'])
    nouns=s['words']-SKIP
    held=bool(s['held'])
    changed=bool(s['changed'])
    for i,a in enumerate(s['menu']):
        verb,*rest=a.lower().split()
        args=[w for w in rest if w not in SKIP and not w.isdigit()]
        shared=sum(w in nouns for w in args)
        flags=(1,held,changed,s['value']>0,a in seen,a in s['actions'][-3:],verb in nouns,
               shared>0,shared>=2,bool(args and args[-1] in nouns))
        idx=WIDTH*(1+VERB.get(verb,0))
        features[i,:WIDTH]=flags
        features[i,idx:idx+WIDTH]=flags
    return features

def relative(values,alive):
    """values [T, scenarios, siblings]. Missing suffixes have zero future return."""
    diff=(values-values.mean(axis=2,keepdims=True))*alive
    scale=np.sqrt((diff**2).sum(axis=(0,2),keepdims=True)/np.maximum(1,alive.sum(axis=(0,2),keepdims=True)))
    return (diff/np.maximum(.05,scale)).clip(-4.,4.).astype(np.float32)

def credits(batches,returns,group=4):
    n=len(returns)
    assert n%group==0 and group==4
    groups=n//group
    total=np.array(returns,dtype=np.float64)
    T=len(batches)
    before=total.copy()
    tail=np.zeros(n)
    alive=np.zeros((T,n),bool)
    future=np.zeros((T,n),np.float64)
    gains=np.zeros((T,n),np.float64)
    for t in reversed(range(T)):
        ids,b=batches[t]
        prev=b[6]
        delta=before[ids]-prev
        assert np.all(delta>=-1e-7)
        before[ids]=prev
        gains[t,ids]=delta
        alive[t,ids]=True
        tail[ids]=delta+DISCOUNT*tail[ids]
        future[t,ids]=tail[ids]
    assert np.allclose(before,0.) and np.allclose(gains.sum(0),total)
    view=(T,groups,group)
    gv=future.reshape(view)
    ls=alive.reshape(view)
    dense=relative(gv,ls)
    # Two unassisted rollouts per scene train the bank even when all four are neutral.
    teacher=relative(gv[:,:,:2],ls[:,:,:2])
    return dense.reshape(T,n),teacher,alive,future

class Bank:
    def __init__(self):
        self.gram=np.zeros((DIM,DIM),np.float64)
        self.cross=np.zeros(DIM,np.float64)
        self.w=np.zeros(DIM,np.float64)
        self.pending=[]
        self.count=0

    def encode(self,states,arm,width):
        X=np.zeros((len(states),width,DIM),np.float32)
        bias=np.zeros((len(states),width),np.float32)
        for j,s in enumerate(states):
            n=len(s['menu'])
            X[j,:n]=describe(s)
            if not s['guided'] or arm not in ('M','P') or not self.count:continue
            z=np.einsum('ij,j->i',X[j,:n],self.w)
            z-=z.mean()
            z=1.25*z/max(.5,float(np.abs(z).max()))
            if arm=='P':
                seed=s['permutation_seed']+len(s['actions'])
                z=np.random.default_rng(seed).permutation(z)
            bias[j,:n]=z
        return X,bias

    def collect(self,batches,advantages):
        # Each informative scene has equal total regression weight.
        groups=advantages.shape[1]
        pool=[[] for _ in range(groups)]
        for t,(ids,b) in enumerate(batches):
            for j,i in enumerate(ids):
                g,r=divmod(i,4)
                if r>=2:continue
                a=advantages[t,g,r]
                if abs(a)>1e-6:
                    pool[g].append((b[7][j],a))
        for pairs in pool:
            if not pairs:continue
            X=np.stack([s for s,a in pairs]).astype(np.float64)
            y=np.asarray([a for s,a in pairs],dtype=np.float64)
            gram=np.einsum('ni,nj->ij',X,X)/len(y)
            cross=np.einsum('ni,n->i',X,y)/len(y)
            assert np.isfinite(gram).all() and np.isfinite(cross).all()
            self.pending.append((gram,cross))
        return sum(bool(z) for z in pool)

    def commit(self):
        self.gram*=.8
        self.cross*=.8
        for q,b in self.pending:
            self.gram+=q
            self.cross+=b
        self.count+=len(self.pending)
        self.pending=[]
        self.w=np.linalg.solve(self.gram+.75*np.eye(DIM),self.cross)
        assert np.isfinite(self.w).all()

    def pack(self):
        assert not self.pending
        return dict(gram=torch.from_numpy(self.gram.copy()),cross=torch.from_numpy(self.cross.copy()),
                    w=torch.from_numpy(self.w.copy()),count=self.count)

    def load(self,d):
        self.gram,self.cross,self.w=[d[k].cpu().numpy().copy() for k in ['gram','cross','w']]
        self.count=d['count']
        assert self.gram.shape==(DIM,DIM) and self.w.shape==self.cross.shape==(DIM,)
