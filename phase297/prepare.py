"""Materialize one neutral work directory beside the existing retail executable and frozen peers."""
from pathlib import Path
import os
import tempfile
import time
import json
import shutil
from subprocess import check_output


def setup(source,root):
    os.umask(0o077)
    folder=root/'trial297'
    reference=root/'trial294'
    initial=root/'trial293'
    pairing=root/'trial296'
    assert (root/'trial64/control.py').is_file()
    assert not folder.exists() and not folder.is_symlink()
    assert root.stat().st_dev==Path('/data').stat().st_dev
    assert shutil.disk_usage(root).free>260_000_000_000
    assert int(check_output(['nvidia-smi','-i','7','--query-gpu=memory.free','--format=csv,noheader,nounits']))>63000
    for d in (reference,pairing):
        assert (d/'exit1').read_text().strip()=='0'
        assert json.loads((d/'output/done1.json').read_text())['complete']
    assert JSON(reference/'output/allocation.json')==JSON(source.parent/'phase293/recorded/allocation.json')
    assert all((initial/name).is_dir() for name in ['source','deps'])
    assert all((reference/'record/episodes'/state/'workflow.spec').is_file() for state in ['s1','p2','v1'])
    start=int(time.time())
    baseline=int(check_output(['du','-s','-B1','.'],cwd=root).split()[0])
    with tempfile.TemporaryFile(dir=root) as f:
        f.write(b'probe')
        f.flush()
        f.seek(0)
        assert f.read()==b'probe'
    folder.mkdir()
    for name in ['record','output','tmp','cache']:
        (folder/name).mkdir()
    for name in ['source','deps']:
        (folder/name).symlink_to(Path('../trial293')/name,target_is_directory=True)
    for key,num in dict(baseline=baseline,start=start,deadline=start+79800,forecast=4_000_000_000).items():
        (folder/key).write_text(str(num))
    for n in ['device.py','binding.py','interactions.py','revision.py']:
        shutil.copyfile(reference/n,folder/n)
    shutil.copyfile(pairing/'experiment.py',folder/'opening.py')
    for n in ['PLAN.md','start.sh','guard.py','lessons.py','adaptation.py','consolidate.py',
              'experiment.py','evaluate.py']:
        shutil.copyfile(source/n,folder/n)
    for number,n in [(125,'schedule.py'),(262,'fit.py')]:
        shutil.copyfile(source.parent/f'phase{number}'/n,folder/n)
    (folder/'mode').write_text('0')
    print('Ready',start,start+79800)


def JSON(path):
    return json.loads(path.read_text())


if __name__=='__main__':
    setup(Path(__file__).resolve().parent,Path.cwd())
