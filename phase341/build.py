"""Only the previous public training inputs and frozen resources are used."""
from io328 import *
import shutil,random
a=Path('../trial328')
assert (a/'guard.exit').read_text().strip()=='0'
for k in ('home','tmp','cache','output'):Path(k).mkdir(exist_ok=True)
for name in ('runenv','simenv','model','data','template.json','output/entryr3'):
    dst=Path(name)
    if not dst.exists():dst.symlink_to(os.path.relpath(a/name,dst.parent))
    assert dst.samefile(a/name)
for name in ('template.py','core.py','devices.py','cards.py','world.py','learn.py','setup.sh'):
    if not Path(name).exists():shutil.copyfile(a/name,name)
shutil.copyfile('../trial340/guard.py','guard.py')
model=read('model/config.json')
per_token=2*model['num_hidden_layers']*model['num_key_value_heads']*model['head_dim']*2
assert per_token==147456
train=read(a/'split.json')['train'][:4]
assert len({x.split('/')[0] for group in train for x in group})==16
save('train.json',train)
src=(a/'sample.py').read_text()
for before,after in [
    ("kv_cache_memory_bytes=3584*1024*1024","kv_cache_memory_bytes=int(os.environ['BUFFER_MIB'])*1024*1024"),
    ("max_num_seqs=8","max_num_seqs=int(os.environ['PARALLEL'])"),
    ("max_num_batched_tokens=4096","max_num_batched_tokens=int(os.environ['BATCH_MAX'])"),
    ("seeds[i]=3284100+","seeds[i]=23290000+"),
    ("s['f']*10000+s['q']*1000","s['f']*100000+s['q']*1000")]:
    assert src.count(before)==1
    src=src.replace(before,after)
Path('engine.py').write_text(src)
fixed=[];warm=[];stats=[]
rng=random.Random(34123)
for f in range(4):
    rows=read(a/out('x'+str(f)))
    assert len(rows)==16 and all(x['f']==f for x in rows)
    pool=[r['p'] for x in rows for r in x['rows']]
    rng.shuffle(pool)
    warm+=pool[:2]
    fixed+=pool[2:50]
    stats.append(dict(f=f,n=len(rows),calls=sum(x['tries'] for x in rows),generated=sum(x['tokens'] for x in rows),
                      decisions=sum(x['n'] for x in rows)))
rng.shuffle(fixed)
assert len(fixed)==192 and max(map(len,fixed))+640<=20480
save('prompts.json',dict(warm=warm,fixed=fixed))
save(out('prior'),dict(stats=stats,kv_bytes=per_token))
print('prompts',len(fixed),'token range',min(map(len,fixed)),max(map(len,fixed)),'KV bytes',per_token)
