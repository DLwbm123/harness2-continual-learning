"""Create an isolated run from the local phase 305 runtime, without old outputs."""
import os, time, json, tempfile, shutil
from pathlib import Path
os.umask(0o077)
old, new = Path('trial305'), Path('trial307')
assert new.resolve() == Path(__file__).resolve().parent
assert os.stat(new).st_dev == os.stat('/data').st_dev
assert int((new/'origin').read_text()) + 10800 > time.time() + 300
assert not (new/'start').exists() and not (new/'weights').exists()
with tempfile.TemporaryFile(dir=new) as f:
    f.write(b'test')
    f.flush()
    f.seek(0)
    assert f.read() == b'test'
for k in ['weights','input','evobench']:
    (new/k).symlink_to((old/k).resolve(strict=True),target_is_directory=True)
cfg=json.loads((new/'weights/config.json').read_text())
assert cfg['num_hidden_layers']==64 and cfg['hidden_size']==5120
assert cfg['quantization_config']['bits']==4
for name in ['cohort.py','cohort.json','actor.py','model.py','policy.py','methods.py',
             'control.py','guard.py','run_stage.py','start.sh']:
    s=(old/name).read_text()
    if name in ('start.sh','guard.py','run_stage.py','model.py'):
        s=s.replace('trial305','trial307').replace('72000','10800')
        s=s.replace('GPU_INDEX=4','GPU_INDEX=7').replace('35500','44000')
        s=s.replace("'-i','4'", "'-i','7'").replace("=='4'", "=='7'").replace('== "4"', '== "7"')
    if name=='start.sh':
        s=s.replace('EXPECTED_BYTES=4000000000','EXPECTED_BYTES=2000000000')
        assert 'GPU_INDEX=7' in s
    if name=='policy.py':
        s=s.replace('enable_prefix_caching=True','enable_prefix_caching=False')
        assert 'enable_prefix_caching=False' in s
    if name=='model.py':
        assert "=='7'" in s and "'-i','7'" in s
    if name=='guard.py':
        assert '== "7"' in s
    (new/name).write_text(s)
for f in new.glob('*.py'):
    compile(f.read_bytes(), f.name, 'exec')
print('ready', len(json.loads((new/'cohort.json').read_text())))
