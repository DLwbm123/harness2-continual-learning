"""Build the runtime from a 315 directory without copying data or model files."""
from pathlib import Path
import sys

def swap(src,*changes):
    for a,b in changes:
        assert src.count(a)==1,a
        src=src.replace(a,b)
    return src

def build(source,dest):
    source,dest=Path(source),Path(dest)
    def read(n):return (source/(n+'.py')).read_text()
    def put(n,s):
        p=dest/(n+'.py')
        compile(s,str(p),'exec')
        if p.exists():assert p.read_text()==s
        else:
            with p.open('x') as f:f.write(s)
    for n in ('agent','core','cohort','world','template','measure','generator','weighting',
              'common','admit','devices','launcher'):
        put(n,read(n))
    put('guard',swap(read('guard'),('deadline-start==64800','deadline-start==82800')))
    put('update',swap(read('update'),("focused=config()[0]=='7'",'focused=False')))
    # Unchanged raw generation. Alternate calls can select only the paths that have forked.
    src=read('sample').split('def compare(',1)[0]
    put('engine',swap(src,
        ('from template import pick,render','from template import pick,render\nfrom rules import review'),
        ('def draw(self,states,family,t,shadow):','def draw(self,states,family,t,live,notes=None):'),
        ("live=[i for i,s in enumerate(states) if not s['stop']]",
         "assert all(not states[i]['stop'] for i in live)\n        if notes is None:notes={}"),
        ('render(self.spec,states[i]', 'render(review(self.spec,notes[i]) if i in notes else self.spec,states[i]'),
        ('req=self.zero if shadow else self.current','req=self.current'),
        ('if not shadow:rows[i]=capture','rows[i]=capture')))
    put('run',swap(read('run'),
        ('for stream in (3128800,3129800):\n        for stage in (2,6):',
         'for mode,stage in (("off",6),("off",2),("on",6)):\n        for stream in (3128800,3129800):'),
        ("label=f'{slot}.{stage}.{stream}'","label=f'{slot}.{stage}.{stream}.{mode}'\n            os.environ['MODE']=mode")))
    put('check',swap(read('check'),
        ("assert label==f'{slot}.{stage}.{stream}'",
         "mode=os.environ['MODE']\n    assert mode in ('on','off') and (mode=='off' or stage=='6')\n    assert label==f'{slot}.{stage}.{stream}.{mode}'"),
        ('from generator import Generate','from generator import Generate\n    from online import Review,final_switches'),
        ('    wait_for_room(BUDGET)\n    agent=Generate()',
         """    enabled=final_switches(slot) if mode=='on' else None
    reuse=mode=='on' and not any(enabled.values())
    if not reuse:
        wait_for_room(BUDGET)
        agent=Review(Generate(),enabled) if mode=='on' else Generate()"""),
        ('    sim=Simulator()', '    sim=Simulator() if not reuse else None'),
        ('            when=time.time()',
         """            if reuse:
                ref=OUT/f'{slot}.{stage}.{stream}.off.{base}.audit'
                src=load(ref)
                assert [r['id'] for r in src['rows']]==[i[1] for i in chosen]
                save(path,dict(rows=src['rows'],seconds=0.,reused=True))
                continue
            when=time.time()
            if mode=='on':agent.reset()"""),
        ('dict(rows=audit,seconds=time.time()-when)',
         "dict(rows=audit,seconds=time.time()-when,reused=False,extra=agent.stats if mode=='on' else {})"),
        ('    finally:sim.close()', '    finally:\n        if sim is not None:sim.close()')))

if __name__=='__main__':build(*sys.argv[1:])
