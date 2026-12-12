"""When every historical row fits, the bounded update should recover joint ridge."""
from storage import Bounded,columns,D_E,D_H,ridge,REG
import torch


def main():
    torch.manual_seed(450)
    model=Bounded("soft",device="cpu")
    data=[]
    targets=[]
    for i in range(3):
        active=torch.tensor([2,5+i])
        cols=columns(active,False)
        x=torch.zeros(22,D_E+D_H)
        x[:,cols]=torch.randn(22,len(cols))/len(cols)**.5
        x[:,0]=.65
        y=torch.rand(22)>.5
        init=torch.randn(22)
        rhs=(2*y.float()-1)*2.2-init
        model.learn(x,y,init,rhs,active)
        data.append(x)
        targets.append(rhs)
        full=torch.cat(data)
        reference=ridge(full,torch.cat(targets))
        drift=float((full@(model.w-reference)).abs().max())
        relative=float((model.w-reference).norm()/reference.norm())
        print(i+1,REG,model.memory_bytes(),drift,relative)
        assert drift<.0002 and relative<.0002


if __name__=="__main__":
    main()
