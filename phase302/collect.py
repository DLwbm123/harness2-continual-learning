"""Run locally with an anonymized terminal export on stdin. No raw records are needed."""
import json, sys
from pathlib import Path
from analysis import compare

H=Path(__file__).resolve().parent

def export(data):
    previous=json.loads((H.parent/'phase301/recorded/summary.json').read_text())['cells']
    resources=data['resources']
    assert resources['episodes']==882 and resources['cells']==45
    assert resources['device']=='4' and resources['exits'][-1]==0
    assert max(resources[k] for k in ('final_bytes','sampled_max_bytes','root_delta'))<50_000_000_000
    assert resources['root_elapsed']<21600
    cells=data['cells']
    result=compare(cells,previous)
    assert len(data['heads'])==12
    assert len(data['retrieval'])==3
    summary=dict(cells=cells,heads=data['heads'],resources=resources,retrieval=data['retrieval'])
    out=H/'recorded'
    out.mkdir(exist_ok=True)
    for f,x in [('summary',summary),('comparison',result)]:
        (out/(f+'.json')).write_text(json.dumps(x,ensure_ascii=False,allow_nan=False,indent=2)+'\n')
    return result

if __name__=='__main__':
    result=export(json.load(sys.stdin))
    print('initial',result['curve'][0]['base'])
    print('terminal',result['curve'][-1])
