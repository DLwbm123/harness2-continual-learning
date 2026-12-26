"""Convert the saved 312 factors in module order. Materialize two small adapters only."""
from pathlib import Path
import json
import torch
from safetensors.torch import load_file, save_file

def main():
    torch.set_num_threads(1)
    base=Path('entryD')
    fmt=json.loads((base/'adapter_config.json').read_text())
    assert fmt['r']==8 and fmt['lora_alpha']==16 and fmt['target_modules']==['q_proj','v_proj']
    previous=load_file(base/'adapter_model.safetensors')
    keys=[f'base_model.model.model.layers.{i}.self_attn.{which}_proj.lora_{factor}.weight'
          for i in range(28,36) for which in ('q','v') for factor in ('A','B')]
    assert set(previous)==set(keys) and len(keys)==32
    for cell,source in [('A','A'),('T','D')]:
        record=torch.load('frozen/'+cell+'.pt',map_location='cpu',weights_only=True)
        assert record['next_stage']==12 and record['arm']==source
        result={}
        for k,p in zip(keys,record['params'],strict=True):
            assert p.shape==previous[k].shape and torch.isfinite(p).all() and p.count_nonzero()>0
            result[k]=p.detach().cpu().bfloat16().contiguous()
        assert sum(v.numel() for v in result.values())==851968
        target=Path('entry'+cell)
        target.mkdir(exist_ok=True)
        (target/'adapter_config.json').write_text(json.dumps(fmt))
        save_file(result,str(target/'adapter_model.safetensors'))
        print(cell,len(result),'factors',sum(t.numel() for t in result.values()))

if __name__=='__main__':main()
