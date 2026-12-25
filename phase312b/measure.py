"""Shared evaluation. The policy never sees a score, a family identity or the diagnostic state."""
import copy
import json
import os
import random
import re
import time
from pathlib import Path
from core import Simulator, credit, observe

OUTPUT=Path('output')
ROLE={'5':'B','7':'D'}[os.environ['SLOT']]
LIMIT=50
KEYS=('win steps rule1000 offer take change place offered_change offered_final '
      'repeat same_menu same_action available_gain label_perturbed label_checks '
      'free_valid chosen_valid unforced_top menu_mass inputs outputs tries fallback prefix_fixed '
      'observation_cuts history_cuts max_input').split()

def describe(states,uid):
    # No interaction or feedback from this calculation can enter action selection.
    words=set(re.findall(r'[a-z0-9]+',states['goal'].lower()))
    v=dict(words=words,value=0.,taken=set(),changed=set(),placed=set(),held=None,evidence=[])
    count={k:0 for k in KEYS}
    count.update(win=int(states['win']),steps=len(states['actions']))
    previous=set()
    old=None
    for i,(action,menu) in enumerate(zip(states['actions'],states['menus'],strict=True)):
        assert action in menu
        if old==menu:count['same_menu']+=1
        if (menu,action) in previous:count['repeat']+=1
        if i and action==states['actions'][i-1]:count['same_action']+=1
        old=menu
        previous.add((menu,action))
        can_gain=False
        for a in menu:
            token=a.split()
            if len(token)<3 or token[1] not in words or token[0] not in ('take','move','put','use','clean','heat','cool'):continue
            nxt=copy.deepcopy(v)
            credit(nxt,a)
            if len(nxt['taken'])>len(v['taken']):count['offer']=1
            if len(nxt['changed'])>len(v['changed']):count['offered_change']=1
            if nxt['value']>v['value']:
                can_gain=True
                if nxt['value']>.999:count['offered_final']=1
        if can_gain:count['available_gain']+=1
        credit(v,action)
    count.update(rule1000=round(1000*v['value']),take=len(v['taken']),change=len(v['changed']),
                 place=len(v['placed']))
    count.update(states['stats'])
    if count['win']:phase='success'
    elif v['value']>.999:phase='full_without_success'
    elif not count['offer']:phase='no_pickup_option'
    elif not count['take']:phase='missed_pickup'
    elif words.intersection({'clean','hot','heat','cool'}) and not count['change']:
        phase='missed_transform' if count['offered_change'] else 'no_transform_option'
    elif 'two' in words and count['take']<2:
        phase='no_second_pickup' if count['place'] else 'no_first_delivery'
    elif count['offered_final']:phase='missed_finish'
    else:phase='no_finish_option'
    return dict(id=uid,phase=phase,metrics=[count[k] for k in KEYS])

def initial(obs,index):
    st=dict(actions=[],obs=[],menus=[],full=[obs[0]],done=False,win=0,
            draw=random.Random(3128800+index),stats={})
    observe(st,[obs[0],list(obs[1])],0)
    return st

def add(s,key,value=1):
    s['stats'][key]=s['stats'].get(key,0)+value

def play(sim,mode,policy,items,base):
    observations=sim.send('start',[x[0] for x in items],audit=True)
    states=[initial(o,base+i) for i,o in enumerate(observations)]
    for t in range(LIMIT):
        live=[i for i,s in enumerate(states) if not s['done']]
        if not live:break
        group=[states[i] for i in live]
        actions=policy(group,mode,t)
        batch=[None]*len(items)
        for i,a in zip(live,actions,strict=True):
            s=states[i]
            assert a in s['menu']
            batch[i]=a
            s['menus'].append(tuple(sorted(s['menu'])))
            s['actions'].append(a)
        observations=sim.send('step',batch)
        for i in live:
            st=states[i]
            obs,win=observations[i]
            if obs is None:
                st['done']=True
                st['win']=int(win)
            else:
                st['full'].append(obs[0])
                observe(st,[obs[0],list(obs[1])],t+1)
    return [describe(st,item[1]) for st,item in zip(states,items,strict=True)]

def save(path,value):
    tmp=path.with_suffix('.tmp')
    tmp.write_text(json.dumps(value,separators=(',',':'),allow_nan=False))
    tmp.replace(path)

def run(policy,modes):
    m=json.loads(Path('cohort.json').read_text())
    items=[(m[f][k][i],f'{f}/{k}/{i}') for k,n in [('probe',6),('held',14)] for i in range(n) for f in range(6)]
    assert len(items)==len({e[0] for e in items})==120
    sim=Simulator()
    try:
        for mode in modes:
            size=8 if mode=='G' else 16
            selected=items[36:] if mode=='G' else items
            for base in range(0,len(selected),size):
                chosen=selected[base:base+size]
                name=ROLE+mode
                path=OUTPUT/f'{name}.{base:03}.json'
                if path.is_file():
                    r=json.loads(path.read_text())
                    assert r['name']==name and [k['id'] for k in r['rows']]==[w[1] for w in chosen]
                    continue
                start=time.time()
                rows=play(sim,mode,policy,chosen,base)
                sec=time.time()-start
                save(path,dict(name=name,seconds=sec,rows=rows))
                print(time.strftime('%FT%TZ',time.gmtime()),'batch',name,base+len(chosen),len(selected),
                      round(sec,2),'s',sum(x['metrics'][KEYS.index('outputs')] for x in rows),'tokens',flush=True)
    finally:
        sim.close()
