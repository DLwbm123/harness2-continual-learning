"""Replay the frozen 312b generation comparison with a fresh fallback seed and more frozen weights."""
from pathlib import Path
import sys

def edit(code,substitutions):
    for src,new in substitutions:
        assert code.count(src)==1,src
        code=code.replace(src,new)
    return code

def write(dst,code):
    compile(code,dst.name,'exec')
    if dst.exists():assert dst.read_text()==code
    else:
        with dst.open('x') as f:f.write(code)

def build(src,dst):
    src,dst=Path(src),Path(dst)
    for n in ['world.py','cohort.py','core.py','template.py','sanity.py']:
        write(dst/n,(src/n).read_text())
    write(dst/'measure.py',edit((src/'measure.py').read_text(),[
        ("ROLE={'5':'B','7':'D'}[os.environ['SLOT']]","ROLE=os.environ.get('CELL','B')"),
        ('3128800+index','3129800+index')]))
    write(dst/'text_eval.py',edit((src/'text_eval.py').read_text(),[
        ("ROLE=='D' and delta","ROLE!='B' and delta"),
        ("if __name__=='__main__':run(Generate(),'G')",
         """if __name__=='__main__':
    if ROLE in ('A','T'):
        from admit import wait_for_room
        wait_for_room()
    run(Generate(),'G')""")]))
    code=(src/'run.py').read_text()
    start,once,rest=code.partition("for i,source in enumerate(['numbers_eval.py','text_eval.py']):")
    assert once and 'subprocess.run' in rest
    write(dst/'run.py',start+"""for key in {'5':'BA','7':'DT'}[slot]:
    done=Path('output',key+'.ok')
    if done.exists():continue
    os.environ['CELL']=key
    print('session',key,flush=True)
    subprocess.run(['./runenv/bin/python','-B','-u','text_eval.py'],check=True)
    done.write_text(str(time.time()))
Path('output',slot+'.done').write_text(str(time.time()))
""")

if __name__=='__main__':build(*sys.argv[1:])
