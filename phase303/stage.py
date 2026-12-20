"""Build a private runtime from an authorized copy of the EvoTrace release."""
from pathlib import Path
import gzip,json,shutil,sys
from cohort import choose

def stage(src,dst):
    here=Path(__file__).resolve().parent
    prev=here.parent/'phase300'
    v1=src/'data/ae_sop/v1'
    cohort=choose(v1)
    dst.mkdir(exist_ok=True,parents=True)
    (dst/'cohort.json').write_text(json.dumps(cohort,indent=2)+'\n')
    for name in ['agent','dataset','runner','session','evaluation/metrics','evaluation/report',
            'execution/tool_env','execution/tool_runtime','execution/episode_verifier',
            'execution/trajectory','methods/controls','methods/ace','methods/reasoningbank',
            'methods/dynamic_cheatsheet','methods/request_records']:
        p=Path('evobench')/(name+'.py')
        (dst/p).parent.mkdir(parents=True,exist_ok=True)
        shutil.copyfile(src/p,dst/p)
    shutil.copyfile(src/'LICENSE',dst/'upstream.LICENSE')
    data=dst/'input'
    data.mkdir(exist_ok=True)
    shutil.copyfile(v1/'manifest.json',data/'manifest.json')
    chosen={row['family'] for row in cohort}
    for n in ['families.jsonl','reference_atoms.jsonl','tool_specs.jsonl']:
        with (data/n).open('w') as out,(v1/n).open() as inp:
            for line in inp:
                if json.loads(line)['family_id'] in chosen:out.write(line)
    keys=set()
    for row in cohort:
        folder=Path('families')/row['source']/row['family']
        (data/folder).mkdir(exist_ok=True,parents=True)
        for split,n in [('acquisition',row['train']),('test',row['test'])]:
            path=folder/(split+'.jsonl.gz')
            with gzip.open(v1/path,'rt') as f:
                ids=[json.loads(l)['instance_id'] for l in f]
            assert len(ids)==len(set(ids))==n and not keys.intersection(ids)
            keys.update(ids)
            shutil.copyfile(v1/path,data/path)
    assert len(keys)==177
    for name in ['cohort.py','actor.py','model.py','methods.py','experiment.py','PLAN.md']:
        shutil.copyfile(here/name,dst/name)
    shutil.copyfile(here.parent/'phase64/control.py',dst/'control.py')
    for name in ('start.sh','guard.py','run_stage.py'):
        text=(prev/name).read_text().replace('trial300','trial303').replace('14400','72000')
        text=text.replace('MIN_FREE=20000','MIN_FREE=50500').replace('free>20000','free>50500')
        text=text.replace('EXPECTED_BYTES=2000000000','EXPECTED_BYTES=4000000000')
        if name=='start.sh':
            flags="""export VLLM_ENABLE_V1_MULTIPROCESSING=0 VLLM_USE_V1=1 VLLM_NO_USAGE_STATS=1 DO_NOT_TRACK=1
export VLLM_CONFIG_ROOT="$HOME/config/v" VLLM_CACHE_ROOT="$HOME/cache/v"
export VLLM_RPC_BASE_PATH="$TMPDIR" NUMBA_CACHE_DIR="$HOME/cache/numba"
export XGRAMMAR_CACHE_DIR="$HOME/cache/xg"
"""
            text=text.replace('export GPU_INDEX=',flags+'export GPU_INDEX=')
        (dst/name).write_text(text)

if __name__=='__main__':
    stage(Path(sys.argv[1]),Path(sys.argv[2]))
