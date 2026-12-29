"""Use the common first update only. No evaluation source, future weights, prior examples or grades."""
from pathlib import Path
import json,sys

def replace_one(code,src,dst):
    assert code.count(src)==1,src
    return code.replace(src,dst)

def build(first,practice,active,dest):
    a,b,c,out=map(Path,(first,practice,active,dest))
    def read(root,k):return (root/(k+'.py')).read_text()
    def put(k,s):
        path=out/(k+'.py')
        compile(s,path.name,'exec')
        if path.exists():assert path.read_text()==s
        else:
            with path.open('x') as f:f.write(s)
    for base in a,b,c:assert int((base/'guard.exit').read_text())==0
    p=a/'output'/'entry0.1'
    assert (p/'state.pt').is_file() and (p/'adapter_model.safetensors').is_file()
    dest=out/'output'/'entry0.1'
    if dest.is_symlink():assert dest.samefile(p)
    else:dest.symlink_to(p.resolve())
    assert "assert not msg.get('audit',False)" in read(a,'world')
    assert "assert not msg.get('audit',False)" in read(a,'reset')
    for k in ('common','admit','devices','core','bridge','world','reset','template','weighting',
              'select_action','observations','forecast','agent'):
        put(k,read(a,k))
    put('actor',read(a,'sample'))
    put('reference',read(a,'update'))
    src=read(b,'practice')
    proposal=src[src.index('def proposal('):src.index('def collect(')]
    put('alternate','from template import pick\nfrom weighting import capture\n\n'+
                    replace_one(proposal,'32520000+','32730000+'))
    # The follow-up measures changes from executed actions, never potential commands in a menu.
    s=read(b,'paths')
    s=s[:s.index('def one_step(')]+s[s.index('def follow('):]
    s=replace_one(s,'from select_action import apply,opportunity','from select_action import apply')
    s=replace_one(s,"assert nxt['value']==s['state']['value']","s['first']=nxt['value']-s['state']['value']")
    s=replace_one(s,"o=int(s['active'] and opportunity(s['state'],s['menu']))","first=s['first']")
    s=replace_one(s,'32540000,32550000','32740000,32750000')
    assert 'opportunity' not in s
    put('paths',s)
    put('launcher',replace_one(read(a,'launcher'),'43650+int(slot)','43920+int(slot)'))
    s=read(c,'guard')
    assert 'deadline-start==57600' in s and 'n>=6000000000' in s
    put('guard',s)

if __name__=='__main__':build(*sys.argv[1:])
