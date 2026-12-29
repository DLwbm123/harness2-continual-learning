"""Report independent task successes, paired changes and search opportunity from replay."""
import json,re,sys
from pathlib import Path
from collections import Counter
def load(p):return json.loads(Path(p).read_text())
OUT=Path('output')
def num(bits):return dict(n=len(bits),correct=sum(bits),rate=sum(bits)/len(bits))
def delta(a,b):
    assert len(a)==len(b)
    return dict(before=sum(a),after=sum(b),n=len(a),delta_pp=100*(sum(b)-sum(a))/len(a),
                wrong_to_right=sum(i<j for i,j in zip(a,b)),right_to_wrong=sum(i>j for i,j in zip(a,b)))
def collect():
    assert Path('evaluated').exists()
    paths=load(OUT/'paths.json')
    assert paths==load('sealed')['paths']
    costs={}
    for ck,episodes in load(OUT/'eval.json').items():
        series=Counter()
        assert len(episodes)==16
        for ep in episodes:
            group='old' if ep['f']<4 else 'new'
            goal=ep['obs'][0].rsplit('Your task is to:',1)[1].lower()
            words=set(re.findall('[a-z0-9]+',goal))
            offers=[a for menu in ep['menus'] for a in menu if a.startswith('take ') and a.split()[1] in words]
            took=[a for a in ep['acts'] if a.startswith('take ') and a.split()[1] in words]
            series[group+'_offered']+=int(bool(offers))
            series[group+'_taken']+=int(bool(took))
            series['fallback']+=ep['fallback'];series['steps']+=len(ep['acts']);series['tokens']+=ep['tokens']
        costs[ck]=dict(series)
    return dict(paths=paths,score=load(OUT/'score.json'),support=load(OUT/'support.json'),costs=costs,
       updates={p.name[5:]:load(p/'stats.json') for p in OUT.glob('entry*') if not p.is_symlink() and (p/'stats.json').is_file()})
def summarize(z):
    scores=z['score']
    for row in scores.values():
        assert set(row)==set('ABE') and [len(row[i]) for i in 'ABE']==[4,4,8]
        assert all(n in (0,1) for f in row.values() for n in f)
    def get(arm,t,fs):
        row=scores[z['paths'][t][arm]]
        return [n for f in fs for n in row[f]]
    arms={}
    for arm in 'RUH':
        arms[arm]={fs:delta(get(arm,'before',fs),get(arm,'after',fs)) for fs in ['A','B','AB','E','ABE']}
        arms[arm]['forgetting_pp']=-arms[arm]['AB']['delta_pp']
    vs={}
    for k in 'RU':
        vs[k]={t:{fs:delta(get(k,t,fs),get('H',t,fs)) for fs in ('AB','E','ABE')} for t in ('before','after')}
        vs[k]['forgetting_reduction_pp']=arms[k]['forgetting_pp']-arms['H']['forgetting_pp']
    ok=all(x['after']['ABE']['delta_pp']>0 and x['after']['AB']['delta_pp']>=0 for x in vs.values())
    return dict(arms=arms,H_against=vs,performance=ok,both=ok and all(x['forgetting_reduction_pp']>0 for x in vs.values()))
if __name__=='__main__':
    if len(sys.argv)>1:print(json.dumps(summarize(load(sys.argv[1])),indent=2))
    else:
        r=collect()
        summary=summarize(r)
        (OUT/'public.json').write_text(json.dumps(r,allow_nan=False))
        (OUT/'report.json').write_text(json.dumps(summary,allow_nan=False))
        print('endpoint',[(k,v['ABE']['after'],v['forgetting_pp']) for k,v in summary['arms'].items()])
