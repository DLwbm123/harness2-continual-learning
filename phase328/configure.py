"""Reuse the frozen, previously materialized runner with no weights or outcomes from it."""
import shutil,os
from pathlib import Path
src=Path('../trial327')
for file in ('simenv','runenv','data','template.json'):
    p=Path(file)
    if not p.exists():p.symlink_to(src/file)
    assert p.samefile(src/file)
for file in ('core.py','template.py','world.py','setup.sh'):
    if not Path(file).exists():shutil.copyfile(src/file,file)
assert "assert not msg.get('audit',False)" in Path('world.py').read_text()
devices=(src/'devices.py').read_text().replace("('sample.py','update.py','check.py')","('sample.py','learn.py','encode.py')")
Path('devices.py').write_text(devices)
for folder in ('tmp','home','cache','output'):Path(folder).mkdir(exist_ok=True)
