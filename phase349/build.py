"""Use prior training artifacts only. The old-training guard is the sole intervention."""
from io328 import *
import shutil,subprocess
prev=Path('../trial348')
assert (prev/'guard.exit').read_text().strip()=='0'
report=read(prev/out('report'))
gate=report.get('gate',{})
assert report['stage'] in ('completed','not_enough')
if gate:
    j,g=gate['J']['advance'],gate['G']['advance']
    choice='G' if g and (not j or gate['direction']) else 'J' if j else 'I'
else:choice='I'
save('source.json',dict(src=choice,gate=gate,study=report['stage']))
for name in ('home','tmp','cache','output'):Path(name).mkdir(exist_ok=True)
for name in ('runenv','simenv','model','data','template.json','train.json','cases.json','output/entryn4',
             'output/entryY','output/anchors.json','output/inputs.json'):
    source=prev/(name if name!='output/entryY' else weights(choice))
    dest=Path(name)
    if not dest.exists():dest.symlink_to(os.path.relpath(source,dest.parent))
    assert dest.samefile(source)
if choice!='I' and not out('targets').exists():out('targets').symlink_to(os.path.relpath(prev/out('targets'),Path('output')))
for name in ('guard.py','world.py','setup.sh','devices.py','cards.py','progress.py','advice.py',
             'options.py','roll.py','ledger.py','template.py','core.py','learn.py','distill.py',
             'prior.py','chain.py','paired.py','receipt.py'):
    shutil.copyfile(prev/name,name)
shutil.copyfile(prev/'update.py','mixed.py')
# Keep eight replicates per question disjoint without changing any decoding settings.
engine=(prev/'engine.py').read_text()
assert engine.count("s['q']*1000+")==1
Path('engine.py').write_text(engine.replace("s['q']*1000+","s['q']*2000+"))
split=read('../trial328/split.json')
train=[split['train'][i] for i in range(4)]+[read('train.json')]
assert list(map(len,train))==[4,4,4,4,9]
assert len({t.split('/')[0] for group in train for t in group})==25
save('cohort.json',train)
print('source',choice,'training parents',list(map(len,train)))
