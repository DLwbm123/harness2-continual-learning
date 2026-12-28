"""Build the four-arm procedure from the actual 315 and 322b runtime sources."""
from pathlib import Path
import sys

def one(s,a,b):
    assert s.count(a)==1,a
    return s.replace(a,b)

def build(prev,study,dest):
    prev,study,dest=map(Path,(prev,study,dest))
    def read(name,root=study):return (root/(name+'.py')).read_text()
    def put(name,code):
        path=dest/(name+'.py')
        compile(code,path.name,'exec')
        if path.exists():assert path.read_text()==code
        else:
            with path.open('x') as out:out.write(code)
    for k in ('core','world','reset','bridge','paths','admit','devices','template','weighting',
              'forecast','observations','select_action','decide','effects'):
        put(k,read(k))
    assert "assert not msg.get('audit',False)" in read('world')
    assert "assert not msg.get('audit',False)" in read('reset')
    put('agent',read('agent',prev))
    s=one(read('common'),'3150000+','32341+')
    s=s[:s.index('def tag(')]+'''def tag(device,stage):
    arm=os.environ['ARM'] if stage else '0'
    assert device in ORDERS and arm in '0123'
    return f'{arm}.{stage}'

def policy(device,stage):
    if not stage:return Path('entryB')
    return OUT/('entry0.1' if stage==1 else 'entry'+tag(device,stage))

'''+s[s.index('def save('):]
    put('common',s)
    s=read('actor')
    s=s[:s.index('def get_scenes(')]+"""def get_scenes(family):
    items=load(Path('train.json'))[family]
    assert len(set(items))==2
    return [items[i//GROUP] for i in range(N)]

"""+s[s.index('class Engine:'):]
    put('sample',s)
    s=one(read('update',prev),"focused=config()[0]=='7'","focused=False")
    s=one(s,'def train(m,rows,stage):','def train(m,rows,stage,batch=None):')
    s=one(s,'    record.update(gradients(m,rows))\n    norm=',"""    record.update(gradients(m,rows))
    from auxiliary import blend
    batch=[] if batch is None else batch
    addition=blend(m,batch,stage,forward)
    record.update(aux=addition['stats'])
    norm=""")
    s=one(s,'    record.update(update=True',"""    from auxiliary import after
    addition['scale']=.5**j
    after(m,addition,forward,start,current)
    record.update(update=True""")
    s=one(s,'record=train(model,rows,stage)',"""batch=load(OUT/(key+'.pairs'))
    record=train(model,rows,stage,batch)
    record.update(selected=len(batch),used=len(batch) if record['update'] else 0)""")
    put('update',s)
    put('judge',read('world',prev))
    put('receiver',one(read('core'),"'world.py'","'judge.py'"))
    s=one(read('measure',prev),'from core import Simulator, credit, observe',
          'from receiver import Simulator, credit, observe')
    s=one(s,"    return [describe(st,item[1]) for st,item in zip(states,items,strict=True)]",
          """    result=[describe(st,item[1]) for st,item in zip(states,items,strict=True)]
    if os.environ['ARM']=='4':
        from review import exposure
        for r,st in zip(result,states,strict=True):
            r['exposed']=exposure(st['goal'],st['menus'],st['actions'],r['id'])
    return result""")
    put('measure',s)
    put('generator',read('generator',prev))
    put('launcher',one(one(read('launcher'),'43600+int(slot)','43650+int(slot)'),
                        '    wait_for_room(BUDGET)',"    if name!='review.py':wait_for_room(BUDGET)"))
    s=one(read('guard'),'deadline-start==28800','deadline-start==82800')
    assert s.count('5000000000')==4 # includes digit substrings of the free floor
    s=s.replace('usage()<5000000000','usage()<15000000000').replace('n>=5000000000','n>=15000000000')
    assert 'n>=15000000000' in s and 'usage()<15000000000' in s
    put('guard',s)

if __name__=='__main__':build(*sys.argv[1:])
