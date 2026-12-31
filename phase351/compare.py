"""Retrospective action-credit analysis. Run on anonymous indicators only."""
from collections import defaultdict,Counter
from pathlib import Path
from statistics import mean
import json,math
def analyze(data,raw=False,stop=False):
    fields=data['fields'];events=data['episodes'];assert len(events)==432
    groups=defaultdict(list);steps=[];totals=Counter();by=defaultdict(list)
    for tag,j,q,r,events1 in events:
        all_rows=[dict(zip(fields,e,strict=True)) for e in events1]
        totals['all']+=len(all_rows)
        totals['invalid']+=sum(1-z['valid']for z in all_rows)
        totals['missing']+=sum(z['valid']-z['aligned']for z in all_rows)
        if stop:all_rows=all_rows[:next((i for i,z in enumerate(all_rows)if not z['valid']),len(all_rows))]
        k='raw_quarters'if raw else'paid_quarters'
        final=sum(z[k]for z in all_rows)
        group=(tag,j,q)
        groups[group].append(final)
        by[tag,j].append(final/4.)
        v=0
        for i,z in enumerate(all_rows):
            z.update(group=group,rep=r,t=i,V=v,final=final,tag=tag)
            v+=z[k]
            z['delta']=z[k]/4
            z['next']=all_rows[i+1]['F'] if i+1<len(all_rows)else 0
            z['up']=int(not z['F'] and z['next'] and not z['delta'])
            z['c']=z['delta']+(z['next']-z['F'])/8
        G=g=short=short0=0.
        for z in all_rows[::-1]:
            G=z['c']+G;g=z['delta']+g
            short=z['c']+.5*short
            short0=z['delta']+.5*short0
            assert G==(final-z['V'])/4-z['F']/8 and g==(final-z['V'])/4
            z.update(G=G,g=g,short=short,short0=short0)
        steps.extend(z for z in all_rows if z['aligned'])
    assert len(groups)==108 and all(len(g)==4 for g in groups.values())
    totals['eligible']=len(steps);totals['varying_groups']=sum(len(set(vals))>1 for vals in groups.values())
    bybucket=defaultdict(list);byF=defaultdict(list)
    for z in steps:
        key=z['group'],z['V']
        bybucket[key].append(z);byF[key,z['F']].append(z)
        vals=groups[z['group']];m=mean(vals)
        sigma=math.sqrt(mean((u-m)**2 for u in vals))
        z['base']=(z['final']-m)/(sigma+1.e-8)if sigma>1.e-12 else 0.
    for group in bybucket.values():
        for name,col in [('Vret','g'),('Phi','G'),('local','short'),('local0','short0'),('one','c')]:
            m=mean(z[col]for z in group)
            for z in group:z[name]=z[col]-m
        f=mean(z['F']for z in group)
        for z in group:assert abs(z['Phi']-z['Vret']-(f-z['F'])/8)<1e-12
    for group in byF.values():
        for name,col in [('Vexact','g'),('Pexact','G')]:
            m=mean(z[col]for z in group)
            for z in group:z[name]=z[col]-m
        assert all(abs(z['Pexact']-z['Vexact'])<1e-12 for z in group)
    subsets={'all':steps,**{k:[z for z in steps if z[k]]for k in ['goal_class','goal_instance','ready','closed','wrong_place','other_go','go','open','up']}}
    subsets['go_up']=[z for z in steps if z['go'] and z['up']]
    def counts(zz):
        return dict(n=len(zz),parents=len(set(z['group'][2]for z in zz)),
             **{k:[sum(z[k]>1.e-9 for z in zz),sum(z[k]< -1.e-9 for z in zz)]for k in
                          ['base','delta','c','Vret','Phi','one','Vexact','Pexact','local0','local']})
    report={}
    for a in ['all','R','C','I']:
        report[a]={k:counts([z for z in xx if a=='all'or z['tag']==a])for k,xx in subsets.items()}
    switch={}
    for k,xx in subsets.items():
        switch[k]={x+'_'+y:[sum(z[x]<=1.e-9 and z[y]>1.e-9 for z in xx),sum(z[x]>1.e-9 and z[y]<=1.e-9 for z in xx),sum(abs(z[x]-z[y])>1.e-9 for z in xx)]for x,y in [('Vret','Phi'),('Vexact','Pexact'),('base','Phi'),('local0','local')]}
    return dict(totals=dict(totals),progress={k:[mean(by[k,j])for j in range(1,5)]for k in 'RCI'},counts=report,changes=switch)
if __name__=='__main__':
    root=Path(__file__).resolve().parent
    data=json.loads((root/'active.json').read_text())
    print(json.dumps({name:analyze(data,**args)for name,args in [('paid',{}),('raw',{'raw':True}),('prefix',{'stop':True})]},indent=2))
