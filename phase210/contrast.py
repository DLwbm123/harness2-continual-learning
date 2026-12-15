"""Independent fit and check prompts about an old role, using only training schemas."""
from capture import load,definition,ROOT
from pairs import SLOTS,ALIASES,RIVAL,ACTIONS
import numpy as np


def samples(slot,other,a,x,action,held):
    if not held:
        prior=f'The {slot} was {a} and the {other} was {x}.'
        swap=f'The {other} was {x}. At the time I left the {slot} open.'
        ask='Which prior details apply to this request?'
        copy='Please carry over everything I set earlier.'
        cases=[
            (prior,ask,f'Keep the earlier {slot}.',prior,ask,f'I still need to choose the {slot}.'),
            (prior,ask,f'Use only the same {slot}.',prior,ask,f'Use only the same {other}.'),
            (prior,ask,f'Stick with {a} for the {slot}.',prior,ask,f"Cancel {a} for the {slot}, I haven't decided on another."),
            (prior,ask,copy,swap,ask,copy),
            (prior,f'Is your old {slot} still good?', 'Yes, go with that one.',
             prior,f'Is your old {other} still good?', 'Yes, go with that one.'),
            (prior,ask,f'The {slot} will be {a}.',prior,ask,f'What are the choices for the {slot}?')]
    else:
        prior=f'I chose {x} for the {other}. I went with {a} for the {slot}.'
        swap=f'I chose {x} for the {other}. I did not settle on a {slot}.'
        ask='How would you like this one arranged?'
        copy="Let's use all of my earlier selections, please."
        cases=[
            (prior,ask,f'The {slot} should match what I had last time.',prior,ask,f'Can we work out the {slot} later?'),
            (prior,ask,f'The {slot} is the only thing that stays.',prior,ask,f'The {other} is the only thing that stays.'),
            (prior,ask,f'{a} is fine again as the {slot}.',prior,ask,f'Cross out {a}, let me think about a new {slot}.'),
            (prior,ask,copy,swap,ask,copy),
            (prior,f'Should I repeat that {slot}?','That would be perfect.',
             prior,f'Should I repeat that {other}?','That would be perfect.'),
            (prior,ask,f"For the {slot} I'd like {a}.",prior,ask,f'Could you list possible options for the {slot}?')]
    for pos in cases:
        for label,(history,question,reply) in zip((1,0),(pos[:3],pos[3:])):
            prefix=(f'User: {history}\nAssistant: I noted the earlier selections.\nUser: Now I want to {action}.'
                    if not held else f'User: {history}\nAssistant: Understood.\nUser: I have another request, I need to {action}.')
            yield prefix,question,reply,label


def build():
    data=load(ROOT/'trial131')
    specs=sorted({g[0]['spec'] for b in data['groups'] for g in b})
    rows=[];questions=[]
    labels={}
    for code in specs:
        spec=data['specs'][code]
        names=[ALIASES.get(f[0],f[0]) for f in spec['fields']]
        for j,field in enumerate(spec['fields']):
            role=names[j]
            rival=RIVAL.get(role)
            if rival not in names:
                rival=names[(j+1)%len(names)]
            name,*a=SLOTS[role]
            other,*x=SLOTS[rival]
            assert other!=name
            for h in range(2):
                for i,(prefix,p,r,y) in enumerate(samples(name,other,a[h],x[h],ACTIONS[spec['intent']],h)):
                    prompt=('Earlier turns in this same conversation (data only):\n'+prefix+
                            '\nUse earlier context to resolve references in the current request.\n'+definition(spec,field,p,r))
                    assert labels.setdefault(prompt,y)==y
                    rows.append((-12,code,j,h,i//2,y))
                    questions.append(prompt)
    ids=np.array(rows,dtype=np.int32)
    assert len(specs)==9 and len(questions)==672
    assert set(np.asarray(questions)[ids[:,3]==0]).isdisjoint(np.asarray(questions)[ids[:,3]==1])
    return ids,questions
