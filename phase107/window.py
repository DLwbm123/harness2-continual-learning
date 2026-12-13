"""Select a head from the mean affinity of up to 16 requests ending here."""
import torch


def match(xs,x,orders):
    centres=torch.stack([s.double().sum(0) for s in xs])
    norms=torch.stack([s.double().square().sum() for s in xs])
    size=norms.new_tensor([len(s) for s in xs])
    bias=(centres.square().sum(1)-norms)/(size*(size-1))
    affinity=2.*(x.double()@centres.T)/size-bias
    prefix=affinity[orders].cumsum(1)
    window=prefix-torch.cat((torch.zeros_like(prefix[:,:16]),prefix[:,:-16]),1)
    chosen=torch.zeros_like(orders).scatter_(1,orders,window.argmax(-1))
    return torch.cat((chosen,affinity.argmax(1)[None]))
