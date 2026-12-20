"""Build a private, single-family runtime from a user-provided upstream release."""
from pathlib import Path
import sys, shutil, json, gzip
from collections import Counter

FAMILY = "wf_after_skill_refactoring"

def stage(source, root):
    root.mkdir(parents=True, exist_ok=True)
    src = source / 'data/ae_sop/v1'
    rows = json.loads((src/'profile.json').read_text())['families']
    def load(x): return x['acquisition_instance_count']+5*x['test_instance_count']
    mid = sorted(rows,key=load)[len(rows)//2]
    assert len(rows)==115 and mid['family_id']==FAMILY and load(mid)==98
    # Only copy the standard-library modules on this benchmark execution path.
    # Leave the two broad package initializers out of the namespace package.
    for name in ('agent','dataset','runner','session','evaluation/metrics','evaluation/report',
                 'execution/tool_env','execution/tool_runtime','execution/episode_verifier',
                 'execution/trajectory','methods/controls'):
        p=Path('evobench')/(name+'.py')
        (root/p).parent.mkdir(parents=True,exist_ok=True)
        shutil.copyfile(source/p,root/p)
    shutil.copyfile(source/'LICENSE',root/'upstream.LICENSE')
    data=root/'input'
    fam=Path('families/after')/FAMILY
    (data/fam).mkdir(parents=True,exist_ok=True)
    shutil.copyfile(src/'manifest.json',data/'manifest.json')
    for name in ['families.jsonl','reference_atoms.jsonl','tool_specs.jsonl']:
        n=0
        with (data/name).open('w') as out, (src/name).open() as f:
            for l in f:
                if json.loads(l)['family_id']==FAMILY:
                    out.write(l)
                    n+=1
        assert n
    ids=set()
    for name,n in [('acquisition',28),('test',14)]:
        path=fam/(name+'.jsonl.gz')
        with gzip.open(src/path,'rt') as f:
            keys=[json.loads(l)['instance_id'] for l in f]
        assert len(keys)==len(set(keys))==n and not ids.intersection(keys)
        ids.update(keys)
        shutil.copyfile(src/path,data/path)
    for num,file in [(125,'schedule.py'),(262,'fit.py'),(297,'consolidate.py'),(64,'control.py')]:
        shutil.copyfile(Path(__file__).resolve().parents[1]/f'phase{num}'/file,root/file)
    print('workflows',len(rows),'median',load(mid),'unique instances',len(ids))

if __name__=='__main__':
    stage(Path(sys.argv[1]),Path(sys.argv[2]))
