"""Export only aggregate timing and resource checks."""
import sys,json
from pathlib import Path
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/'phase210'))
from resources import run


if __name__=='__main__':
    folder=HERE.parent/'runs'/'phase236'
    out=run(244,236,folder)
    result=json.loads((folder/'244'/'complete.json').read_text())['inspection']
    assert len(result)==out['test_native']['different']+1
    assert all(x['matches_saved']!=x['matches_cached'] for x in result)
    out['numerical_review']=result
    (HERE/'recorded'/'resources.json').write_text(json.dumps(out,separators=(',',':'))+'\n')
    out.pop('jobs')
    print(out)
