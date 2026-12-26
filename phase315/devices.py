"""Private physical device assignments. The two slot IDs are stable trial keys only."""
from pathlib import Path
import os
import sys
import tempfile

MIN_MIB=30000

def physical(slot):
    ids=Path('assigned').read_text().split()
    assert len(set(ids))==len(ids)==2 and all(x in '01234567' and len(x)==1 for x in ids)
    return dict(zip(('5','7'),ids,strict=True))[slot]

def child_paths():
    """Keep compiler helpers in this same data directory, without using the absolute installation path."""
    if not sys.platform.startswith('linux') or not os.environ.get('RUN_ROOT'):return
    if Path(sys.argv[0]).name not in ('sample.py','update.py','check.py'):return
    here=Path('/proc/self/cwd')
    if not here.samefile(os.environ['RUN_ROOT']):raise RuntimeError('unexpected work directory')
    exe=here/'runenv/bin/python'
    if not exe.samefile(sys.executable):raise RuntimeError('unexpected interpreter')
    sys.executable=str(exe)
    tmp=str(here/'tmp')
    assert Path(tmp).samefile(os.environ['TMPDIR'])
    os.environ.update(TMPDIR=tmp,TMP=tmp,TEMP=tmp)
    tempfile.tempdir=tmp
    binpath=here/f'runenv/lib/python{sys.version_info.major}.{sys.version_info.minor}/site-packages/triton/backends/nvidia/bin'
    if os.access(binpath/'ptxas',os.X_OK):
        os.environ['TRITON_PTXAS_PATH']=str(binpath/'ptxas')
        # The backend uses realpath for these two entries even when the interpreter
        # is launched via the working directory. Keep the exact same installed files.
        from triton.backends.nvidia import driver
        inc,lib=binpath.parent/'include',binpath.parent/'lib'
        if len(driver.include_dirs)==1 and inc.samefile(driver.include_dirs[0]) and lib.samefile(driver.libdevice_dir):
            driver.include_dirs[:]=[str(inc)]
            driver.libdevice_dir=str(lib)

child_paths()
