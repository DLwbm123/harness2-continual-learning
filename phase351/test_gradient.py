from pathlib import Path
import sys,json
d=Path(__file__).resolve().parent
sys.path.insert(0,str(d.parent/'phase328'))
import torch
import torch.nn.functional as F
import online,credits,learn
torch.manual_seed(21);torch.set_num_threads(1)
class Model(torch.nn.Module):
 def __init__(self):
  super().__init__()
  self.w=torch.nn.Parameter(torch.randn(7,6));self.params=[self.w];self.device=self.w.device
 @property
 def net(self):return self
 def hidden(self,r,key):
  h=torch.tensor(r['p']+r['y'][:-1])
  return self.w[h[len(r['p'])-1:]]
 def logp(self,h):return F.log_softmax(h/.85,dim=-1)
 backward_row=learn.Learner.backward_row
m=Model()
g=[];records=[]
for j,adv in enumerate([.5,.7,-.3,-.9]):
 rows=[];vals=[]
 for n in [1,13,65,77]:
  rows.append(dict(p=[6,j],y=torch.randint(6,(n,)).tolist(),m=[]))
  vals.append(dict(reply=n,length=min(6,n),aux=0.,aligned=True,reply_total=156,rows=4))
 g.append(dict(rows=rows,adv=adv));records.append(vals)
ref=learn.Learner.gradient(m,g,'plain')
res=online.gradient(m,g,records)
print('off error',float((res-ref).abs().max()))
assert torch.allclose(ref,res,atol=2e-7,rtol=1e-5)
loss=0
for j,(group,seq)in enumerate(zip(g,records)):
 for i,(r,x)in enumerate(zip(group['rows'],seq)):
  x['aux']=(2*j-i)/5.
  v=-m.logp(m.hidden(r,'p')).gather(1,torch.tensor(r['y'])[:,None]).flatten()
  loss+=v.sum()*group['adv']/(4*156)+v[-x['length']:].mean()*x['aux']/16
res=online.gradient(m,g,records)
ref=torch.autograd.grad(loss,m.w)[0].flatten()
print('signed command gradient error',float((res-ref).abs().max()))
assert torch.allclose(ref,res,atol=2e-7,rtol=1e-5)
