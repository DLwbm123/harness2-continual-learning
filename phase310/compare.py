"""Compare two development runs with the same frozen split. No files are modified."""
from pathlib import Path
import json,sys

base=Path(__file__).resolve().parent
sys.path.insert(0,str(base.parent/'phase309'))
from analyze import contrast,analyze

def compare(old,new):
    assert old['families']==new['families']
    assert old['columns']==new['columns']
    left,right=analyze(old),analyze(new)
    result={'start_mismatches':{},'arms':{}}
    for key in ['retention','transfer']:
        counts=contrast(new['before'][key],old['before'][key])
        result['start_mismatches'][key]=counts['gained']+counts['lost']
    for k,a in new['arms'].items():
        b=old['arms'][k]
        co=left['arms'][k]['cost']
        cn=right['arms'][k]['cost']
        q=a['placements']
        assert len(q)==36 and sum(q[i] for i in range(36) if i//3%6==4)==0
        result['arms'][k]=dict(
            placements_by_family=[sum(v for i,v in enumerate(q) if i//3%6==f) for f in range(6)],
            full=[co['full'],cn['full']],active=[co['active'],cn['active']],
            transfer=contrast(a['transfer'],b['transfer']),
            retention=contrast(a['retention'],b['retention']))
    result['delta_S_minus_A_wins']=(right['arms']['S']['transfer']['wins']-right['arms']['A']['transfer']['wins']
        -left['arms']['S']['transfer']['wins']+left['arms']['A']['transfer']['wins'])
    return result
if __name__=='__main__':
    def read(folder):return json.loads((folder/'recorded'/'summary.json').read_text())
    print(json.dumps(compare(read(base.parent/'phase309'),read(base)),indent=2))
