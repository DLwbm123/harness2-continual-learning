"""Paired comparisons from anonymous counts. Never called by the learner."""
from collections import Counter
import json
from pathlib import Path
from statistics import mean
from cohort import ARMS,SEEDS

Q=[0,25,50,75,100]
# In the order base / retrieval / ReasoningBank / ACE.
# Main paper table 3, appendix table 14 and figures 30 and 31.
FLASH={'initial':45.8,'final':[47.3,50.7,59.7,67.2],'gain':[1.5,4.9,13.9,21.4]}
DENSE={'initial':41.3,'gain':[-.63,2.30,12.50,20.81]}
BY_LEVEL=[[64.4,68.5,78.4,83.7],[47.7,52.5,62.7,70.0],[30.3,31.7,38.5,48.3]]
GAIN_LEVEL=[[3.1,7.2,17.1,22.4],[0.,4.7,14.9,22.3],[1.6,3.,9.8,19.7]]

def cell_summary(rows):
    assert rows
    n=sum(len(r['full']) for r in rows)
    wins=sum(sum(r['full']) for r in rows)
    return dict(attempts=n,wins=wins,fsr=100*wins/n,amr=100*mean(r['amr'] for r in rows),
                pooled=100*sum(sum(r['correct']) for r in rows)/sum(sum(r['applicable']) for r in rows),
                calls=sum(sum(r['calls']) for r in rows),endings=dict(Counter(v for r in rows for v in r['stop'])))

def paired(left,right):
    assert len(left)==len(right)
    won=lost=0
    for a,b in zip(left,right,strict=True):
        assert a['seed']==b['seed'] and a['family']==b['family'] and a['applicable']==b['applicable']
        for x,y in zip(a['full'],b['full'],strict=True):
            won+=int(x>y)
            lost+=int(x<y)
    return dict(fsr_pp=100*(won-lost)/(5*len(left)),acquired=won,lost=lost,
                amr_pp=100*mean(a['amr']-b['amr'] for a,b in zip(left,right)))

def summarize(cells,seeds=SEEDS):
    idx={(r['seed'],r['checkpoint'],r['family'],r['arm']):r for r in cells}
    assert len(idx)==len(cells)
    for r in cells:
        assert len(r['full'])==len(r['applicable'])==len(r['correct'])==len(r['stop'])==len(r['calls'])==5
        assert r['full']==[int(c==t) for c,t in zip(r['correct'],r['applicable'])]
        assert all(0<=c<=t and t>0 for c,t in zip(r['correct'],r['applicable']))
        assert abs(r['fsr']-mean(r['full']))<1e-8
        assert abs(r['amr']-mean(c/t for c,t in zip(r['correct'],r['applicable'])))<1e-8
    groups={r['family']:r['level'] for r in cells}
    assert Counter(groups.values())=={0:3,1:3,2:3}
    def group(which,level):
        ff=sorted(k for k,v in groups.items() if level is None or v==level)
        def pick(arm,p):
            return [idx[s,p,f,arm] for s in which for f in ff]
        table={}
        for j,arm in enumerate(ARMS):
            a=pick(arm,0)
            b=pick(arm,100)
            d=paired(b,a)
            end=paired(b,pick('base',100))
            net=d['fsr_pp']-paired(pick('base',100),pick('base',0))['fsr_pp']
            ref=FLASH['final'][j] if level is None else BY_LEVEL[level][j]
            gain=FLASH['gain'][j] if level is None else GAIN_LEVEL[level][j]
            terminal=cell_summary(b)['fsr']
            row=dict(checkpoints=[cell_summary(pick(arm,p)) for p in Q],gain=d,vs_base=end,
                     net_gain_pp=net,vs_flash_final_pp=terminal-ref,vs_flash_gain_pp=d['fsr_pp']-gain)
            if level is None:
                row['vs_dense_initial_pp']=cell_summary(a)['fsr']-DENSE['initial']
                row['vs_dense_gain_pp']=d['fsr_pp']-DENSE['gain'][j]
            table[arm]=row
        return table
    return dict(unique_test_items=45,seeds=seeds,checkpoints=Q,overall=group(seeds,None),
                by_level=[group(seeds,i) for i in range(3)],
                by_seed={str(s):group([s],None) for s in seeds})


def sensitivity(cells, draws=2000, random_seed=303):
    """Appendix J, Table 13. Independent draws of families and orders, paired across conditions.

    Descriptive percentile intervals only. The nine selected families are a fixed subset.
    Each cell has five cases so averaging the per-cell FSR gives each case equal weight.
    """
    import random
    rng = random.Random(random_seed)
    families = sorted({r['family'] for r in cells})
    keys = [(s, f) for s in SEEDS for f in families]
    lookup = {(r['seed'], r['family'], r['arm'], r['checkpoint']): r for r in cells}
    assert len(keys) == 27
    metrics = {}
    for seed, family in keys:
        def score(arm, pct):
            return sum(lookup[seed, family, arm, pct]['full'])
        for arm in ARMS:
            start, end = score(arm, 0), score(arm, 100)
            for name, value in [('gain', end-start), ('vs_base', end-score('base',100)),
                                ('net_gain', end-start-score('base',100)+score('base',0))]:
                metrics.setdefault((arm, name), []).append(value)
    samples = {key: [] for key in metrics}
    for _ in range(draws):
        fidx = rng.choices(range(len(families)), k=len(families))
        sidx = rng.choices(range(len(SEEDS)), k=len(SEEDS))
        sel = [s*len(families)+f for s in sidx for f in fidx]
        for key, values in metrics.items():
            samples[key].append(100*sum(values[i] for i in sel)/(5*len(sel)))
    def interval(ns):
        vals = sorted(ns)
        def quantile(p):
            pos = (draws-1)*p
            i = int(pos)
            return vals[i]+(pos-i)*(vals[i+1]-vals[i])
        return [quantile(.025),quantile(.975)]
    return dict(draws=draws, random_seed=random_seed, fsr_pp_95={
        arm: {key: interval(vals) for (name,key), vals in samples.items() if name==arm}
        for arm in ARMS})


def diagnostics(data):
    cells = data['cells']
    def at(arm, pct):
        return sorted((r for r in cells if r['arm']==arm and r['checkpoint']==pct),
                      key=lambda r:(r['seed'],r['family']))
    output = {}
    for arm in ARMS:
        final, base = at(arm,100), at('base',100)
        profile = Counter()
        for t in data['training']:
            if t['arm']==arm:
                profile.update(t['stats'])
        assert profile['episodes']==396
        families = {}
        for f in data['families']:
            name = f['family']
            subset = lambda rows: [r for r in rows if r['family']==name]
            x, y, b = subset(at(arm,0)), subset(final), subset(base)
            families[name] = dict(initial=cell_summary(x), final=cell_summary(y),
                                  vs_base=paired(y,b))
        transitions = Counter()
        for x,y in zip(base,final,strict=True):
            assert (x['seed'],x['family'])==(y['seed'],y['family'])
            for a,b,s,t in zip(x['full'],y['full'],x['stop'],y['stop'],strict=True):
                if a!=b:
                    transitions[('gain' if b else 'loss')+'_'+s+'_to_'+t]+=1
        output[arm] = dict(training=dict(profile),families=families,
                           all_tests=cell_summary([r for r in cells if r['arm']==arm]),
                           paired_transitions_vs_base=dict(transitions))
    return output


def build_report(data):
    result = summarize(data['cells'])
    result['diagnostics'] = diagnostics(data)
    result['sensitivity'] = sensitivity(data['cells'])
    return result

if __name__=='__main__':
    target=Path(__file__).resolve().parent/'recorded'
    data=json.loads((target/'summary.json').read_text())
    results=build_report(data)
    (target/'comparison.json').write_text(json.dumps(results,indent=2,allow_nan=False)+'\n')
    for name,row in results['overall'].items():
        print(name,round(row['checkpoints'][0]['fsr'],2),round(row['checkpoints'][-1]['fsr'],2),
              round(row['gain']['fsr_pp'],2),round(row['vs_base']['fsr_pp'],2))
