"""Command-only loss with identical reasoning prefixes on the two sides."""
import torch
import torch.nn.functional as F
from measure import target

def score(model,context,command):
    row=dict(p=context,y=command)
    h=model.hidden(row,'p')
    j=torch.tensor(command,device=h.device)
    assert len(h)==len(j)>0
    return model.logp(h).gather(1,j[:,None]).sum()

@torch.no_grad()
def scores(model,data):
    return [[float(score(model,x['p'],y))for y in x['commands']]for x in data]

def objective(model,tag,x,reference):
    winner=int(x['verified']<0)
    length=sum(map(len,x['commands']))
    if tag=='C':
        y=x['commands'][winner]
        return -score(model,x['p'],y)/len(y),len(y)
    a,b=[score(model,x['p'],y)for y in x['commands']]
    m=(a-b)-(reference[0]-reference[1])
    delta=x['logged']if tag=='D'else x['verified']
    return F.softplus(m)-target(delta)*m,length
