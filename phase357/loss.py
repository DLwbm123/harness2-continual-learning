"""An action return updates only the command tokens, conditional on the student's own prior text."""
import torch

def loss(model,row):
    h=model.hidden(row,'p')
    ids=torch.tensor(row['y'],device=h.device)
    return -model.logp(h).gather(1,ids[:,None]).mean()
