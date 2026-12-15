"""Prepare restricted working folders. Upstream files and answer-bearing data stay local."""
from pathlib import Path
import json,shutil,sys
import prepare

BASE=Path('runs/phase247')
SRC=Path(__file__).parent.resolve()
ARMS=['P','ER','F','Z','H','U','T','J','K','G']
SEEDS=[350,351,352]
def stage(n):
    root=BASE/'outgoing'
    out=root/f'trial{n}'
    out.mkdir(mode=0o700,parents=True,exist_ok=False)
    def copy(name):shutil.copyfile(SRC/name,out/name)
    if n==247:
        copy('fetch.py')
        return out
    script={248:'encode',249:'pilot',250:'pilot',251:'seal',253:'blind'}[n]
    cfg={248:dict(splits=['train','dev']),249:dict(splits=[],source=248,seed=350),
         250:dict(splits=[],source=248,seed=350),251:dict(splits=[],source=248,seeds=SEEDS,arms=ARMS),
         253:dict(splits=['test'],fitted=251,seeds=SEEDS)}[n]
    for name in ('prepare.py','encode.py'):copy(name)
    shutil.copyfile(SRC/(script+'.py'),out/'experiment.py')
    if n!=248:
        code=(SRC/'fit.py').read_text()
        if n==249:
            # Reproduce the pre-revision arm list; the extra function is not called.
            code=code.replace('ARMS='+str(tuple(ARMS)).replace(' ',''),'ARMS='+str(tuple(ARMS[:7])).replace(' ',''))
            assert 'ARMS='+str(tuple(ARMS[:7])).replace(' ','') in code
        (out/'fit.py').write_text(code)
    (out/'setup.json').write_text(json.dumps(cfg))
    for split in cfg['splits']:
        src=BASE/(split+'.json')
        if split=='test':
            assert all(set(x)=={'texts'}for x in json.loads(src.read_text()))
        shutil.copyfile(src,out/src.name)
    return out
if __name__=='__main__':
    if sys.argv[1]=='prepare':prepare.prepare(BASE)
    else:print(stage(int(sys.argv[1])))
