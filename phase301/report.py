"""Compare the same task positions between model configurations and between arms."""
import json
from pathlib import Path
import runpy

here=Path(__file__).resolve().parent
earlier=here.parent/'phase300'
def load(path):
    return json.loads((path/'recorded'/'summary.json').read_text())

def contrast(x,y):
    assert x['applicable']==y['applicable']
    def delta(key):
        values=[a-b for a,b in zip(x[key],y[key],strict=True)]
        return dict(net=sum(values),wins=sum(d>0 for d in values),losses=sum(d<0 for d in values))
    return dict(full=delta('full'),requirements=delta('correct'),
                fsr_pp=100*(x['fsr']-y['fsr']),amr_pp=100*(x['amr']-y['amr']))

def compare():
    cur=load(here)
    rows=runpy.run_path(str(earlier/'report.py'))['summarize'](cur)
    prior={(r['checkpoint'],r['arm']):r for r in load(earlier)['cells']}
    assert set(rows)==set(prior)
    for k,r in rows.items():
        assert r['applicable']==prior[k]['applicable']
    assert cur['resources']['device']=='4' and cur['resources']['episodes']==294
    for arm in ('base','memory','joint'):
        print('terminal, 30B vs 4B',arm,contrast(rows[100,arm],prior[100,arm]))
    print('memory over no update',contrast(rows[100,'memory'],rows[100,'base']))
    for pct in (25,50,75,100):
        print('joint over memory',pct,contrast(rows[pct,'joint'],rows[pct,'memory']))
    audit=json.loads((here/'recorded'/'audit.json').read_text())
    print('trajectory changes',sum(int(r['changed']) for r in audit['terminal']))
    print('acquisition full',audit['acquisition_full'])

if __name__=='__main__':
    compare()
