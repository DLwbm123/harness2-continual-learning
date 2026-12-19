"""Rebuild the tables from aggregates. No model, data, or network required."""
from pathlib import Path
import json


def table(folder):
    def read(name):
        return json.loads((folder/(name+'.json')).read_text())

    s=read('summary')
    train,resources,audit=map(read,('training','resources','audit'))
    scores=s['scores']
    assert len(scores)==26 and len(train)==4
    assert all(x['exit']==0 for x in resources['attempts'])
    assert all('people' not in x for x in scores.values())
    assert sum(x['n'] for k,x in scores.items() if not s['hooks'][k]['reuse'])==resources['usage']['evaluation']['n']
    for group,record in audit.items():
        cols,counts=record['order'],record['patterns']
        for j,name in enumerate(cols):
            assert sum(counts.values())==scores[name]['n']
            assert sum(int(k[j])*v for k,v in counts.items())==scores[name]['correct']
    early_mid='m_seq_early','m_joint_early','b_base_early'
    idx=audit['old']['order'].index
    common={k:n for k,n in audit['old']['patterns'].items() if all(k[idx(c)]=='1' for c in early_mid)}
    assert sum(common.values())==s['shared_start']['n']
    print('arm    mid40 mid100 end40 end100   lost fixed    new      strict40->100')
    for arm in ['base','seq','slow','fast','joint']:
        def get(stage,slot):
            return scores['_'.join(('b' if arm=='base' else stage,arm,slot))]
        a,b,c,d,e=(get('m','early'),get('m','late'),get('f','early'),get('f','late'),get('f','new'))
        delta=s['changes'][arm]
        for key,first,last in [('total',a,d),('history',a,b),('learn_at_100',b,d),
                               ('learn_at_40',a,c),('history_after',c,d)]:
            pair=delta[key]
            assert pair['fixed']-pair['broken']==last['correct']-first['correct']
            assert s['strict_changes'][arm][key]['delta']==last['strict']-first['strict']
        if arm!='base':
            lost=sum(n for k,n in common.items() if k[idx('f_'+arm+'_late')]=='0')
            assert lost==s['shared_start']['lost'][arm]
        print(f"{arm:6} {a['correct']:3}   {b['correct']:3}   {c['correct']:3}   {d['correct']:3}/{d['n']} "
              f"{delta['total']['broken']:4} {delta['total']['fixed']:4}   {e['correct']:2}/{e['n']}    "
              f"{a['strict']}->{d['strict']}")
    print('shared initial correct and final losses',s['shared_start'])
    print('directions admitted',[sum(d['used'] for d in x['directions']) for x in train])
    print('source visits covered',s['coverage'])
    for arm in ('seq','joint','current','random','similar'):
        m=scores['f_'+arm+'_new']
        print(arm,m['correct'],'/',m['n'],'history',m['breakdown']['history'],'updates',m['breakdown']['update'])


if __name__=='__main__':
    table(Path(__file__).resolve().parent/'recorded')
