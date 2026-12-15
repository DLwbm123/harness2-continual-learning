"""Generate compact, aggregate preparation and development evidence, no prompts."""
from pathlib import Path
import json
from audit import metrics
import numpy as np
def load(r,n):
    p=r/str(n)
    assert (p/'exit1').read_text().strip()=='0'
    return json.loads((p/'complete.json').read_text())
def report(r):
    a,b=[load(r,n)for n in [249,250]]
    assert all(v==b['acc'][k] for k,v in a['acc'].items())
    x=load(r,248)
    meta={'sizes_and_label_word_audit':json.loads((r/'audit.json').read_text()),'stats':x,
          'first_arms':list(a['acc']),'second_arms':list(b['acc']),'common_predictions_metric_equal':True}
    meta['development']={k:metrics(np.asarray(m))for k,m in b['acc'].items()}
    meta['development_accuracy_matrices']=b['acc']
    meta['actions']={arm:[d['arm'][arm]for d in b['logs'][1:]]for arm in ('T','J','K','G')}
    return meta
if __name__=='__main__':
    r=Path('runs/phase247');out=Path(__file__).resolve().parent/'recorded'
    out.mkdir(exist_ok=True)
    meta=report(r)
    (out/'development.json').write_text(json.dumps(meta,indent=2,allow_nan=False)+'\n')
    for name,d in meta['development'].items():
        print(name,'%.2f %.2f %.2f %.2f'%(d['ap'],d['forgetting'],d['old'],d['last']))
    for k in meta['actions']:print(k,[d['alpha']for d in meta['actions'][k]])
