"""Generic short-goal prompt. The template used for labels only appears in examples()."""
from io328 import *

def prompt(tok,goal,steps):
    history='\n'.join(z['act']+' | '+z['obs'][:160] for z in steps[-6:]) or '(empty)'
    text=('You plan the next part of a household task. Read the original goal and recent interactions. '
          'Return only the short immediate objective in ordinary English, or KEEP to leave the goal unchanged. '
          'Do not give a command, explanation or list.\nOriginal goal: '+goal+'\nRecent interactions:\n'+history)
    return tok.apply_chat_template([{'role':'user','content':text}],tokenize=False,
                                   add_generation_prompt=True,enable_thinking=False)

def normalize(answer):
    text=answer.text.strip()
    if answer.finish_reason=='length' or not text or len(text)>120 or '\n' in text:return ''
    if text.upper().rstrip('.')=='KEEP':return ''
    return text

def examples():
    from prepare import form
    from panel import training
    cases={x['idx']:x for x in training()}
    goals={x['q']:x['goal'] for x in read('../trial331/output/choices.json')}
    table={}
    def emit(q,goal,steps,target):
        hist=[dict(act=z['act'],obs=z['obs'][:160]) for z in steps[-6:]]
        key=(goal,tuple((v['act'],v['obs']) for v in hist))
        record=dict(q=q,goal=goal,steps=hist,text=target)
        if key in table:assert table[key]['text']==target
        else:table[key]=record
    pattern=form()
    for x in read('../trial332/output/fitG.json'):
        if not x['ok'] or x['idx'] not in cases:continue
        c=cases[x['idx']]
        q=c['q']
        assert q==x['q']
        g=goals[q]
        short=pattern.format(c['item'].split()[0],g.split()[-1].rstrip('.'))
        prefix=c['prefix']
        emit(str(q),g,prefix[:-1],'KEEP')
        for t in range(len(x['steps'])):
            emit(str(q),g,prefix+x['steps'][:t],short)
        emit(str(q),g,prefix+x['steps'],'KEEP')
    for i in range(4):
        for ep in read('../trial328/output/x'+str(i)+'.json'):
            if ep['rep']!=0:continue
            clean=[]
            for z in ep['steps']:
                if not z['valid'] or not z['after']:break
                clean.append(z)
                if z['act'].startswith('take '):break
            emit(f'old.{i}.{ep["q"]}',ep['goal'],clean,'KEEP')
    return list(table.values())
