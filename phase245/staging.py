"""Create isolated input sets for BFCL training or blind prediction; no answers are copied."""
import json,sys
from pathlib import Path
from shutil import copyfile
from prepare import R
ROOT=Path(__file__).resolve().parent

def export(run):
    runners=json.loads((ROOT/'programs.json').read_text())
    spec=runners[str(run)]
    cfg=spec['cfg']
    training=spec['entry']=='stream'
    name='development' if cfg['dev'] else 'learn' if training else 'hold'
    actions={'stream','compare'}
    assert spec['entry'] in actions
    out=R/'outgoing'/('trial'+str(int(run)))
    out.mkdir(exist_ok=False,parents=True,mode=0o700)
    for file in ['world','chat','rollout','model','memory','factors','teach','stream','compare']:
        src=ROOT/(file+'.py')
        if file in spec.get('sources',{}):src=ROOT/spec['sources'][file]
        copyfile(src,out/(file+'.py'))
    if spec.get('repair'):copyfile(ROOT/'repair.py',out/'repair.py')
    copyfile(ROOT.parent/'phase169/exact.py',out/'exact.py')
    copyfile(out/(spec['entry']+'.py'),out/'experiment.py')
    (out/'cfg.json').write_text(json.dumps(cfg))
    data=json.loads((R/(name+'.json')).read_text())
    assert all('ground_truth'not in row and 'id'not in row and 'path'not in row for row in data.values())
    copyfile(R/(name+'.json'),out/'inputs.json')
    copyfile(R/(name+'_order.json'),out/'order.json')
    return out
if __name__=='__main__':print(export(int(sys.argv[1])))
