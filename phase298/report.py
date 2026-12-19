"""Print primary, fallback and call-only counts without private data."""
import json
from pathlib import Path
from math import isclose

root=Path(__file__).resolve().parent/'recorded'


def read(name):
    return json.loads((root/(name+'.json')).read_text())


def check():
    s=read('summary')
    decomposed=read('by_reference')
    training=read('learning')
    arms=s['results']
    assert set(arms)=={'base','useq','uslow','ufast','ujoint','gseq','gslow'}
    assert len(training)==8
    print('branch   first  final  old-loss  call-first  call-final  text-final  tool   value')
    for k,item in arms.items():
        d=decomposed['arms'][k]
        for point in ['acquired','final']:
            rows=item[point]['groups']
            total=item[point]['total']
            part=d[point]
            assert len(rows)==4 and all(row['n']==48 for row in rows)
            assert all(sum(r[key] for r in rows)==v for key,v in total.items())
            assert total['correct']==part['calls_correct']+part['fallback_correct']
            assert total['fallback']==part['n_fallback']==192-part['n_calls']
            assert sum(part['call_outcomes'].values())==part['n_calls']
            assert sum(n for n,_ in part['calls_by_task'])==part['calls_correct']
        paths=d['old_calls_frozen_acquired_final']
        assert sum(paths.values())==d['old_call_change']['n']
        assert sum(v for key,v in paths.items() if key[1:]=='10')==d['old_call_change']['lost']
        assert sum(v for key,v in paths.items() if key[1:]=='01')==d['old_call_change']['gained']
        a=item['acquired']['total']
        z=item['final']['total']
        old=item['old_change']
        assert item['acquired']['groups'][3]==item['final']['groups'][3]
        assert a['correct']-z['correct']==old['lost']-old['gained']
        assert isclose(item['forgetting_pp'],100*(old['lost']-old['gained'])/144,abs_tol=0.00006)
        print(f"{k:<8} {a['correct']:>5} {z['correct']:>6} {item['forgetting_pp']:>8.2f}"
              f" {d['acquired']['calls_correct']:>11} {d['final']['calls_correct']:>11}"
              f" {d['final']['fallback_correct']:>11} {z['tool_hits']:>6} {z['value_hits']:>7}")
    for name,u in s['paired'].items():
        a,b=name.split('-')
        diff=arms[a]['final']['total']['correct']-arms[b]['final']['total']['correct']
        assert diff==u['gained']-u['lost']
    for tag in ('u','g'):
        groups=[training[f'step{tag}{t}'] for t in range(4)]
        assert [v['selected'] for v in groups]==[0,4,8,12]
        assert all(sum(d['used'] for d in v['directions'])<=1 for v in groups)
        print(tag,'teacher changes',sum(v['changed'] for v in groups),
              'spectral directions', [sum(d['used'] for d in v['directions']) for v in groups])
    print('Full set and split by reference form. Old loss in percentage points.')


if __name__=='__main__':
    check()
