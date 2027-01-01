"""Read only the adapters deployed for sampling. Calculate relative norms without a dense map."""
import json
from pathlib import Path
from math import sqrt
import numpy as np

def read_net(tag,folder=Path("output")):
    p = folder / ('entry' + tag) / 'adapter_model.safetensors'
    params = {}
    with p.open('rb') as f:
        header = json.loads(f.read(int.from_bytes(f.read(8), 'little')))
        buf = f.read()
    for k,v in header.items():
        if k == '__metadata__':
            continue
        assert v['dtype'] == 'BF16'
        a,b = v['data_offsets']
        words = np.frombuffer(buf[a:b], dtype='<u2').astype('<u4')
        params[k] = (words << 16).view('<f4').astype(np.float64).reshape(v['shape'])
    assert len(params)==32
    return params

def compare(a,b):
    # ||BA - DC||_F^2 via the small Gram matrices. Multiplicative LoRA scale is 2.
    value = 0.
    for name in a:
        if '.lora_A.' not in name:
            continue
        key = name.replace('.lora_A.', '.lora_B.')
        left = np.hstack([a[key], -b[key]])
        right = np.vstack([a[name], b[name]])
        v = ((left.T@left) * (right@right.T)).sum()
        assert v >= -1e-15
        value += max(v,0)
    return 2*sqrt(value)

def audit():
    nets = {k:read_net(k) for k in ('G4','R1','B1','S1','P1')}
    out = {}
    for left,right in [('R1','G4'),('P1','G4'),('B1','G4'),('S1','G4'),('B1','R1'),('P1','R1'),('P1','B1'),('P1','S1')]:
        out[left+'_'+right]=compare(nets[left],nets[right])
    return out

if __name__=='__main__':print(json.dumps(audit()))
