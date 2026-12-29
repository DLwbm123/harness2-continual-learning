"""Materialize the 328 actor with only the previous training split and checkpoints."""
from pathlib import Path
import os,json,shutil
src=Path('../trial328')
assert Path('deadline').is_file()
assert (src/'guard.exit').read_text().strip()=='0'
def copy(k):
    if not Path(k).exists():shutil.copyfile(src/k,k)
def link(k):
    if not Path(k).exists():Path(k).symlink_to(os.path.relpath(src/k,Path(k).parent))
    assert Path(k).samefile(src/k)
for k in ('runenv','simenv','data','model','template.json'):link(k)
for k in ('world.py','core.py','template.py','io328.py','devices.py','cards.py','setup.sh'):copy(k)
for k in ('output','cache','home','tmp'):Path(k).mkdir(exist_ok=True)
for k in ('entrya','entryr1','entryr2'):link('output/'+k)
def sub(s,k,v):
    assert s.count(k)==1,k
    return s.replace(k,v)
s=(src/'sample.py').read_text()
s=sub(s,'import cards','import cards\nfrom options import build,hint as propose,target')
s=sub(s,'        self.sim=Simulator()', '''        self.sim=Simulator()
        self.table={}''')
s=sub(s,'                advice=mem[s[\'q\']] if mem else \'\'','''                assert mode=='plain' and hint in ('H','U') and mem is None
                s['choice']=''
                obj=target(s['goal'])
                if any(a.startswith('take '+obj+' ') for a in menu):s['used']=True
                advice=''
                if not s['used']:
                    trial=3294100+s['f']*10000+s['q']*1000+s['rep']*200+t
                    advice,s['choice']=propose(self.table[s['f']][s['q']],hint,s['goal'],menu,s['actions'],trial)
                    assert not s['choice'] or s['choice'] in menu''')
s=sub(s,'                if hint and not s[\'used\']:'+'\n                    advice=cards.apply_card(hint,s[\'goal\'],menu,s[\'actions\'])'+'\n                    if advice:s[\'used\']=True','')
s=sub(s,"augmented[i] if advice and (mem or mode=='check') else plain","augmented[i] if advice else plain")
s=sub(s,"(m if mem else p)","(m or p)")
s=sub(s,"records[i]=dict(p=p,m=m,y=y)","records[i]=dict(p=p,m=m,y=y,t=t)")
s=sub(s,'dict(menu=s[\'menus\'][-1],act=act,valid=valid',"dict(recommend=s['choice'],menu=s['menus'][-1],act=act,valid=valid")
start=s.index('    def digest(')
s=s[:start]+s[s.index('    def play(',start):]
start=s.index('    def perform(')
s=s[:start]+'''    def conduct(self):
        for f,source in enumerate(('a','r1','r2'),1):
            self.table[f]=build(Path('../trial328'),f)
            items=[(*x,r) for x in sim_targets('train',[f]) for r in range(4)]
            for arm in (('H','U') if f%2 else ('U','H')):
                key=arm+str(f)
                if out(key).exists():continue
                rows=[]
                log('begin',key)
                for j in range(0,len(items),8):
                    block=out(key+'_'+str(j))
                    if not block.exists():
                        save(block,self.play(items[j:j+8],source,'plain',hint=arm))
                    rows+=read(block)
                assert len(rows)==16
                save(out(key),rows)
                log('done',key,len(rows),sum(r['tokens'] for r in rows))
if __name__=='__main__':
    actor=Actor()
    try:actor.conduct()
    finally:actor.sim.close()
'''
compile(s,'sample.py','exec')
Path('sample.py').write_text(s)
old=(src/'guard.py').read_text()
old=sub(old,'LIMIT = 25_000_000_000','LIMIT = 6_000_000_000')
old=sub(old,'return int(r.stdout.split()[0]), shutil.disk_usage(".").free','''used=int(r.stdout.split()[0])
            if used+int(Path('earlier_bytes').read_text())>=35_000_000_000:raise RuntimeError('series storage')
            return used, shutil.disk_usage(".").free''')
Path('guard.py').write_text(old)
x=json.loads((src/'split.json').read_text())
s={'train':x['train']}
Path('split.json').write_text(json.dumps(s))
assert len({z.split('/')[0] for g in s['train'] for z in g})==16
