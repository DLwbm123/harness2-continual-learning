"""Check local matrix products on the original training path. Return each original
product, not the reference. Then repeat the full trajectory with the independent
summation order. Discrete sampling can amplify sub-ulp rounding differences.
"""
from pathlib import Path
import json
import math

def check_source(text,folder):
    import numpy as np
    code=text
    for a,b in [('X','s.p[0]'),('h','s.p[2]'),('G','s.p[2].T'),('X.T','dh'),('h.T','G')]:
        old=a+'@'+b
        assert code.count(old)==1
        code=code.replace(old,'product('+a+','+b+')')
    scope={'__name__':'probe'}
    exec(compile(code,'input.py','exec'),scope)
    out=[]
    for sparse in (True,False):
        item=json.loads((folder/f'{int(sparse)}_full_200.json').read_text())
        info=dict(calls=0,worst=0.)
        def checked(a,b):
            # The Accelerate backend can set flags even for bounded inputs.
            with np.errstate(divide='ignore',over='ignore',invalid='ignore'):
                c=a@b
            ref=np.einsum('ij,jk->ik',a,b,optimize=False)
            delta=float(np.max(np.abs(c-ref)))
            if not math.isfinite(delta) or delta>1e-9:
                raise ArithmeticError((delta,a.shape,b.shape))
            info['calls']+=1
            info['worst']=max(info['worst'],delta)
            return c
        scope['product']=checked
        same=scope['run'](tuple(item['job']))
        deviation=max(abs(same[k]-v) for k,v in item['metrics'].items())
        info.update(sparse=sparse,replay_metric_deviation=deviation,original_final=same['final'])
        scope['product']=lambda a,b:np.einsum('ij,jk->ik',a,b,optimize=False)
        with np.errstate(divide='raise',invalid='raise',over='raise'):
            ref=scope['run'](tuple(item['job']))
        info['alternative_final']=ref['final']
        info['alternative_max_abs_metric']=max(abs(same[k]-v) for k,v in ref.items())
        out.append(info)
    return dict(numpy=np.__version__,blas=np.show_config(mode='dicts')['Build Dependencies']['blas']['name'],cases=out)

if __name__=='__main__':
    print(json.dumps(check_source(Path('input.py').read_text(),Path('samples')),indent=2))
