"""Frozen official comparisons. Read only anonymous outcomes, never private dialogues or states."""
import json
import numpy as np

from report import REC,SIZES,interval,arrays,phase,save,summary
from sensitivity import from_arrays

TRIALS=((224,226),(228,230),(232,234))
SEEDS=(350,351,352)
CURVE='P T UH UT MT NT AT ET IT XT'.split()
AVERAGES={'Mavg':['MT','NT'],'Uavg':['UT','QT','RT']}
EXTRA=('UT-O UT-UH UT-UF UT-T UT-H UT-Mavg UT-MT UT-NT QT-UT RT-UT JT-UT '
       'Uavg-Mavg F-Z H-F T-H T-F UF-UZ AH-AF AT-AH AT-AF AT-UT ET-AT ET-IT '
       'IT-AT XT-UT Hc-Pc Tc-PTc UTc-PUTc ATc-PATc ETc-PETc').split()
FOCUS=('UT-P UT-O UT-UH UT-UF UT-T UT-H UT-Mavg UTc-PUTc Uavg-P QT-P RT-P JT-P '
       'AT-P AT-AF AT-AH ET-P IT-P ET-AT ET-IT XT-UT').split()


def linear(items):
    return tuple(np.mean(q,axis=0) for q in zip(*items))


def add_averages(scores):
    for tag,keys in AVERAGES.items():
        scores[tag]=linear([scores[k] for k in keys])
    return scores


def pooled(tables):
    assert all(list(t)==list(tables[0]) for t in tables)
    return {k:linear([t[k] for t in tables]) for k in tables[0]}


def compare(scores,key,mask=None):
    a,b=key.split('-')
    return summary(scores,[(a,1),(b,-1)],mask)


def subset(scores,ops):
    return {k:(v[...,ops],w) for k,(v,w) in scores.items()}


def short(p):
    q=p['new']
    return dict(new=q['mean'],ci=q['ci'],alternate=p['alternate'],old=p['old_vector'][0],
                source=p['old_vector'][1],forget=p['old_vector'][2],
                groups=[[v['new']['mean'],v['old_vector'][0]] for v in p['groups']])


def primary_rule(p):
    return [bool(v['new']['ci'][0]>0 and v['old_vector'][0]>=-1.e-10) for v in p['groups']]


def validate(d):
    for k in ('transfer','pretransfer','base','post','final','before'):
        assert d[k].dtype==bool
    assert d['transfer'].shape==(2,128,32,2,20,24)
    assert d['adaptation'].shape==(2,128,2,2,len(CURVE))
    assert np.array_equal(d['order'][:64],d['order'][64:])
    assert np.array_equal(d['schedule'][0],d['schedule'][1])
    assert np.array_equal(d['schedule'][0].sum(0),[92,143]*3)
    assert np.array_equal((d['schedule'][0]>0).sum(0),[58]*6)
    assert np.all((d['adaptation']>=0)&(d['adaptation']<=100))
    for field in ('post','final','before'):
        assert not d[field][...,np.arange(32)>=SIZES[:,None]].any()
    # The last task's immediate score coincides with its endpoint.
    last=d['order'].argsort(-1)==7
    assert not ((d['post']!=d['final'])&last[None,:,None,:,None]).any()


def curves(blocks,t,scores):
    middle=np.mean([d['adaptation'][t] for d in blocks],axis=0)
    lines={}
    for i,k in enumerate(CURVE):
        before=scores[k][1][:,[5,8]]
        after=scores[k][1][:,[6,9]]
        lines[k]=np.concatenate([before[:,:,None],middle[...,i],after[:,:,None]],axis=-1)
    lines['Mavg']=(lines['MT']+lines['NT'])/2
    def pack(u):
        return dict(mean=u.mean(0),area=u.mean((0,2)),within=(u[:,:,-1]-u[:,:,0]).mean(0),
                    by_group=[v.mean(0) for v in np.split(u,2)])
    results={k:pack(v) for k,v in lines.items()}
    for key in ['UT-P','UT-T','UT-UH','UT-Mavg','AT-P','ET-P','IT-P','ET-AT','ET-IT','XT-UT']:
        a,b=key.split('-')
        results[key]=pack(lines[a]-lines[b])
    return results


def retention(blocks,t,scores,key):
    def per_position(d,a,field):
        idx=[d['arms'].index(k) for k in AVERAGES.get(a,[a])]
        f=d[field][t][:,idx].mean(1).sum(-1)*100/SIZES
        return np.take_along_axis(f,d['order'],1)
    a,b=key.split('-')
    def contrast(field):
        return np.mean([per_position(d,a,field)-per_position(d,b,field) for d in blocks],axis=0)
    old=contrast('final')
    drop=contrast('post')-old
    assert np.allclose(old.mean(1),scores[a][1][:,0]-scores[b][1][:,0])
    assert np.allclose(drop[:,:7].mean(1),scores[a][1][:,2]-scores[b][1][:,2])
    return dict(position=old.mean(0),groups=[g.mean(0) for g in np.split(old,2)],
                forgetting=drop.mean(0),exclude_five=drop[:,[0,1,2,3,5,6]].mean())


def diagnostics(blocks,t):
    out=[]
    for seed,d in zip(SEEDS,blocks):
        sel=d['selection'][t]
        mask=d['schedule'][t,:,0]>0
        diag=d['transport'][t]
        ui=d['arms'].index('UT')
        xi=d['arms'].index('XT')
        start=d['pretransfer'][t,:,0,[ui,xi]]
        # This is agreement of whole-dialogue outcomes, separate from the floating row check.
        out.append(dict(seed=seed,different_EI=int((sel[:,1]!=sel[:,2]).sum()),
                        different_EA=int((sel[:,1]!=sel[:,0]).sum()),
                        fallback=int((d['weak'][t,:,0]==0).sum()),
                        max_rotated_error=d['rotation'][t].max(),
                        t6_rotated_disagreements=int((start[0]!=start[1]).sum()),
                        max_relative=diag[:,:,1].max(0),clipped_paths=(diag[:,:,2]>0).sum(0),
                        active=int(mask.sum()),mean_active=diag[mask].mean(0)))
    return out


def run():
    ops=np.array(json.loads((REC/'test_only.json').read_text()),bool)
    assert ops.shape==(20,) and ops.sum()==16
    cohorts=[[phase(n) for n in pair] for pair in TRIALS]
    blocks=[]
    for a,b in cohorts:
        validate(a)
        validate(b)
        assert np.array_equal(a['base'],cohorts[0][0]['base'])
        assert np.array_equal(b['base'],cohorts[0][1]['base'])
        for k in set(a)-{'transfer','pretransfer','base'}:
            assert np.array_equal(a[k],b[k]),k
        d={k:a[k] for k in a}
        for k in ('transfer','pretransfer','base'):
            d[k]=np.concatenate([a[k],b[k]],-1)
        blocks.append(d)
    del d
    order=blocks[0]['order']
    for x in blocks[1:]:
        for k in ('arms','base','schedule','order','counts'):
            assert np.array_equal(x[k],blocks[0][k])
    assert len({tuple(row) for row in order})==64
    results=dict(trials=TRIALS,seeds=SEEDS,base=blocks[0]['base'].mean()*100,
                 test_only=ops.tolist(),settings=[])
    for t in (0,1):
        per_seed=[add_averages(arrays(d,t)) for d in blocks]
        scores=pooled(per_seed)
        unadapted=blocks[0]['base'].mean(-1)*100
        vs_initial={k:interval(v[0][:,-1,0].mean(0)-unadapted) for k,v in scores.items()}
        summaries={k:summary(scores,[(k,1)]) for k in scores}
        contrasts=list(dict.fromkeys([k+'-P' for k in scores if k!='P']+EXTRA))
        pairs={key:compare(scores,key) for key in contrasts}
        active=blocks[0]['schedule'][t,:,0]>0
        differences=dict(eligible={k:compare(scores,k,active) for k in
                                  ['UT-P','UT-H','UT-T','UT-UH','UT-UF','QT-P','RT-P','XT-UT']})
        for k in ('UT-P','UT-O','UT-UH','UT-UF','UT-T','UT-Mavg','AT-P','ET-P','IT-P','XT-UT'):
            item=pairs[k]
            assert np.isclose(item['old_vector'][2],item['old_vector'][3]-item['old_vector'][4])
            assert np.isclose(item['new']['mean'],item['checkpoints'][-1])
        parts=[pooled([add_averages(arrays(pair[i],t)) for pair in cohorts]) for i in (0,1)]
        for k in scores:
            for j in (0,1):
                assert np.allclose((parts[0][k][j]+parts[1][k][j])/2,scores[k][j])
        def compact(v):
            return {k:short(compare(v,k)) for k in FOCUS}
        diagnostics_by_order={k:from_arrays(order,scores,*k.split('-')) for k in FOCUS}
        fast=curves(blocks,t,scores)
        passed={k:primary_rule(pairs[k]) for k in ['UT-P','UT-O','UT-Mavg','ET-AT','ET-IT']}
        required=['UT-P','UT-O'] if t==0 else ['UT-P']
        results['settings'].append(dict(vs_initial=vs_initial,absolute=summaries,pairs=pairs,
             curves=fast,seeds=[compact(p) for p in per_seed],cohorts=[compact(p) for p in parts],
             novel=compact(subset(scores,ops)),old_by_order={k:retention(blocks,t,scores,k) for k in FOCUS},
             passed=passed,main=all(all(passed[k]) for k in required),
             sensitivity=diagnostics_by_order,assignment=diagnostics(blocks,t),**differences))
    results['joint_pass']=all(q['main'] for q in results['settings'])
    return results


def quick(d):
    print('original / interval pass', [s['main'] for s in d['settings']], 'joint',d['joint_pass'])
    for i,s in enumerate(d['settings']):
        print(i,'init',d['base'],'P endpoints',[s['absolute']['P']['new']['mean'],*s['absolute']['P']['old_vector'][:2]])
        for key in FOCUS:
            q=s['pairs'][key]
            print(key,np.round([q['new']['mean'],*q['new']['ci'],q['alternate'],*q['old_vector'][:3],
                                *[v['new']['mean'] for v in q['groups']]],4))


if __name__=='__main__':
    d=run()
    save('confirmation.json',d)
    quick(d)
