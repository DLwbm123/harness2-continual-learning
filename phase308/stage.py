"""Materialize an isolated, GPU7-only runtime from the previous guarded runner."""
from pathlib import Path
import json,os,shutil,time,tempfile
src=Path('trial307')
to=Path('trial308')
os.umask(0o077)
assert to.resolve()==Path(__file__).resolve().parent
assert to.stat().st_dev==Path('/data').stat().st_dev
assert shutil.disk_usage(to).free>260_000_000_000
assert not (to/'start').exists() and not (to/'input').exists()
assert time.time()-int((to/'origin').read_text())<10400
with tempfile.TemporaryFile(dir=to) as f:
    f.write(b'probe')
    f.flush()
    f.seek(0)
    assert f.read()==b'probe'
for name in ('input','weights','evobench'):
    (to/name).symlink_to((src/name).resolve(strict=True),target_is_directory=True)
cfg=json.loads((to/'weights/config.json').read_text())
assert cfg['hidden_size']==5120 and cfg['num_hidden_layers']==64 and cfg['quantization_config']['bits']==4
assert len(list((src/'record').glob('fit-*.json.gz')))==36 and (src/'record/books.json.gz').exists()
for name in ('actor.py','policy.py','model.py','cohort.json','guard.py','control.py','run_stage.py','start.sh'):
    s=(src/name).read_text().replace('trial307','trial308')
    if name=='policy.py':
        assert 'enable_prefix_caching=False' in s and 'max_num_batched_tokens=4096' in s
        s=s.replace('max_num_batched_tokens=4096','max_num_batched_tokens=24576')
    if name=='start.sh':
        s=s.replace('MIN_FREE=44000','MIN_FREE=52000')
        assert 'GPU_INDEX=7 MIN_FREE=52000' in s
    if name=='run_stage.py':
        s=s.replace('free>44000','free>52000')
        assert 'now+10800' in s and 'free>52000' in s
    (to/name).write_text(s)
for f in to.glob('*.py'):
    compile(f.read_bytes(),f.name,'exec')
print('staged')
