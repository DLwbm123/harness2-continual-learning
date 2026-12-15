"""Independent development cohort and training-schema questions in separate forwards."""
import time
import torch
from capture import HERE,questions,encode,new_model,cleanup,done
from contrast import build

start=time.time()
assert torch.cuda.device_count()==1 and not (HERE/'complete.json').exists()
assert not any((HERE/k).exists() for k in ('events.npz','local_ids.json','labels.json','train.npz'))
rows,prompts=questions(HERE)
ids,samples=build()
assert set(ids[:,1]).isdisjoint(rows[:,5]) and set(samples).isdisjoint(prompts)
live=new_model()
summary={}
summary['contrast']=encode(live,ids,samples,'contrast',strict=True)
summary['primary']=encode(live,rows,prompts,'primary',strict=True)
summary['secondary']=encode(live,rows,prompts,'secondary',8,strict=True)
done(start,train_gt=False,inputs=summary)
cleanup()
