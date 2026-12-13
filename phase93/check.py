"""Generated two groups to check that the current item can escape a confidently wrong history."""
from types import SimpleNamespace as Box
from pathlib import Path
import runpy
import torch


def check():
    api=runpy.run_path(str(Path(__file__).with_name("experiment.py")),run_name="pilot")
    from memory84 import fit_readout
    torch.set_num_threads(1)
    eye=torch.eye(77)
    job=Box(u=eye,b=eye,model=Box(head=(None,eye),options=list(range(77)),norm=Box(forward=lambda x,y:(x+y,y))))
    rooms=[]
    for i in range(2):
        z=torch.arange(400)%4+i*4
        x=eye[z]
        w=fit_readout(x,z,77)
        h=torch.bincount(z,minlength=77)
        rooms.append(Box(bank=Box(x=x,winner=z),h=h,theta=h,last=z,fixed=w,revised=w))
    assert api["conflict"]([a.h.tolist() for a in rooms],4,1)
    z=torch.arange(1605)%4
    z[1600:]+=4
    x=eye[z]
    answers,masks,f,b,layer,meta=api["deploy"](job,rooms,eye,dict(main=x,skip=x*0,v=x,x=x,y=z))
    assert sum(b)>0 and b[1600] and answers[1600][-1]==int(z[1600]) and answers[1600][2]!=int(z[1600])
    print("checked causal fallback on a fabricated task change",b[1598:1604])


if __name__=="__main__":
    check()
