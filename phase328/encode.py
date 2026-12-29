"""Rank only previously completed public memory cards by normalized final token embeddings."""
from io328 import *
import devices
import torch
import torch.nn.functional as F
from core import Simulator
from transformers import AutoTokenizer,AutoModel
cfg=read('request.json')
stage=cfg['stage']
assert 1<=stage<=3 and not Path('sealed').exists()
docs=[m for j in range(stage) for m in read(out('notes'+str(j))) if m]
assert len(docs)>=3, 'not enough usable public memory cards'
assert torch.cuda.device_count()==1
sim=Simulator()
try:
    obs=sim.send('start',[item for _,_,item in sim_targets('train',[stage])],False)
    queries=[x[0].rsplit('Your task is to:',1)[1].strip() for x in obs]
finally:sim.close()
token=AutoTokenizer.from_pretrained('./index',local_files_only=True,padding_side='left')
model=AutoModel.from_pretrained('./index',torch_dtype=torch.bfloat16,local_files_only=True).eval().to('cuda')
with torch.no_grad():
    batch=token(queries+docs,padding=True,truncation=True,max_length=1024,return_tensors='pt').to('cuda')
    reps=model(**batch,use_cache=False).last_hidden_state[:,-1].float()
    reps=F.normalize(reps,dim=-1)
    scores=reps[:len(queries)]@reps[len(queries):].T
    assert torch.isfinite(scores).all()
    ranking=scores.argsort(descending=True,stable=True)[:,:3].tolist()
save(out('lookup'+str(stage)),['\n'.join(docs[i] for i in row) for row in ranking])
log('ranked',stage,len(docs),len(queries))
