"""CPU diagnostics of adapter matrices. Private examples remain on the machine."""
import torch
from pathlib import Path
torch.set_num_threads(1)
stack={}
for k in 'ASRH':
 f=Path('output')/(k+'.pt')
 if not f.exists():continue
 z=torch.load(f,weights_only=True,map_location='cpu')
 if z['next_stage']!=12:continue
 P=z['params'];assert len(P)==32
 L=P[::2];R=P[1::2]
 assert all(x.shape[0]==8 for x in L)
 assert all(x.shape[1]==8 for x in R)
 # No full weight reconstruction: norm squared factors by cyclic invariance.
 ss=torch.stack([4*((b.T@b)*(a@a.T)).sum() for a,b in zip(L,R)])
 assert torch.isfinite(ss).all()
 print(k,'steps',sorted(set(int(a['step']) for a in z['optimizer']['state'].values())),
    'nonzero',int((ss>0).sum()),'qv_frobenius',round(float(ss[::2].sum().sqrt()),6),round(float(ss[1::2].sum().sqrt()),6))
 stack[k]=(L,R,ss)
if 'A' in stack:
 for k,(L,R,ss) in stack.items():
  if k=='A':continue
  la,ra,sa=stack['A']
  overlap=torch.stack([4*((b.T@y)*(a@x.T)).sum() for a,b,x,y in zip(L,R,la,ra)])
  print(k,'vs_A','cosine',round(float(overlap.sum()/(sa.sum()*ss.sum()).sqrt()),6),'dist',round(float((sa.sum()+ss.sum()-2*overlap.sum()).clamp_min(0.).sqrt()),6))
