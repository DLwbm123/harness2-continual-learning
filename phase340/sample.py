"""Fixed public prefixes, four cues, no simulated steps and no native scores."""
from io328 import *
import devices
import re
from engine import Actor,SamplingParams
from advice import _track
from template import pick,render
from repair import rescue

FINISH=re.compile(r'\b(?:already (?:put|placed|moved|done|finished|completed|achieved|fulfilled|accomplished)|(?:task|goal|objective) (?:is |has been |was )?(?:already )?(?:done|met|satisfied|achieved|complete[d]?|fulfilled|accomplished)|no (?:more |further )?(?:steps?|actions?) (?:are |is )?(?:needed|necessary|required)|nothing (?:more |else )?to do)\b',re.I)

def directive(s,cue,pattern):
    goal=s['goal']
    obj,dest=goal.split()[2],goal.split()[-1].rstrip('.')
    if cue=='N':return goal
    if cue=='T':return pattern.format(obj,dest)
    assert cue in ('C','G')
    tag='Target count: 2.' if cue=='C' else f"Placed count: {s['done']}."
    return f'{goal} {tag} Next, put the item you are holding in the {dest}.'

def prompt(e,s,cue,pattern):
    # After at least one action, the formatter uses obs[1:] only.
    actions=[x['act'] for x in s['steps']]
    obs=['']+[x['obs'] for x in s['steps']]
    assert actions and actions[-1].startswith('take ') and s['steps'][-1]['after']==s['menu']
    return render(e.spec,obs,actions,directive(s,cue,pattern),s['menu'])

def destination(s,cmd):
    if not cmd:return 0
    assert cmd in s['menu']
    _,placed,held,*_=_track(s['steps'],s['menu'])
    obj,dest=s['goal'].split()[2],s['goal'].split()[-1].rstrip('.')
    prev=[v for k,v in placed.items() if k.startswith(obj+' ') and v.startswith(dest+' ')]
    assert len(prev)==s['done'] and held.startswith(obj+' ')
    if cmd.startswith(('move ','put ')):
        assert ' '.join(cmd.split()[1:3])==held
    elif not cmd.startswith(('go to ','open ')):return 0
    return int(' '.join(cmd.split()[-2:])==prev[0] if prev else cmd.split()[-2]==dest)

def batch(e,net,cue,base,ss,pattern):
    prompts=[prompt(e,s,cue,pattern) for s in ss]
    lens=[len(e.tokens(x)) for x in prompts]
    assert max(lens)+640<20480
    chosen=rescue(e,ss,range(len(ss)),prompts,net)
    rows=[];cost=[0,0];invalid=[]
    for rep in range(3):
        answers=[None]*len(ss)
        raw=[[] for _ in ss]
        for attempt in range(2):
            todo=[i for i,x in enumerate(answers) if not x]
            if not todo:break
            args=[SamplingParams(temperature=.85 if rep else 0.,max_tokens=640,top_p=1.,top_k=-1,
                    seed=15400000+(base+i)*1000+rep*10+attempt) for i in todo]
            outputs=e.generate([prompts[i] for i in todo],args,net)
            for i,outp in zip(todo,outputs,strict=True):
                y=outp.outputs[0]
                cost[0]+=1;cost[1]+=len(y.token_ids)
                answers[i]=pick(y.text,ss[i]['menu'])[0]
                if not answers[i]:raw[i].append(dict(text=y.text,reason=y.finish_reason))
        for i,s in enumerate(ss):
            choice=answers[i]
            ok=int(bool(choice))
            logs=raw[i]
            assert len(logs)==2 if not ok else len(logs)<2
            if logs:invalid.append(dict(idx=base+i,rep=rep,errors=logs))
            field=any('Action:' in x['text'] for x in logs)
            finish=any(FINISH.search(x['text']) for x in logs)
            trunc=any(x['reason']=='length' for x in logs)
            macro=destination(s,chosen[i])
            direct=destination(s,choice)
            rows.append(dict(net=net,cue=cue,idx=base+i,q=s['q'],done=s['done'],rep=rep,
                    valid=ok,first=int(not logs),toward=direct,fixed=direct if ok else macro,
                    menu=macro,correctable=(1-ok)*macro,finish=int(not ok and finish),
                    trunc=int(not ok and trunc),missing=int(not ok and not field),outside=int(not ok and field)))
    return dict(rows=rows,cost=cost,lens=lens,invalid=invalid)

def main():
    states=read('panel.json')
    assert Path('sealed').exists() and len(states)==80
    pattern=read('form.json')
    e=Actor()
    for net in ('r3','base'):
        for cue in 'NTCG':
            for j in range(0,len(states),8):
                path=out(net+cue+str(j))
                if not path.exists():save(path,batch(e,net,cue,j,states[j:j+8],pattern))
                log('saved',net,cue,j+8,read(path)['cost'])

if __name__=='__main__':main()
