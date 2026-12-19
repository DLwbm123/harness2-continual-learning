"""Prespecified mixed endpoint, plus post hoc call / fallback decomposition."""
import sys
import json
from collections import Counter
from pathlib import Path
from score import score, full, compare, paired


def reason(ref,pred):
    if pred is None:
        return 'no_parsed_call'
    if ref==pred:
        return 'correct'
    if [k for k,_ in ref]!=[k for k,_ in pred]:
        return 'name_or_count'
    def keys(rows):
        return sorted((k,tuple(a for a,b in pairs)) for k,pairs in rows)
    return 'values' if keys(ref)==keys(pred) else 'parameter_names'


def audit(src):
    root=src/'received'
    inputs=json.loads((src/'inputs.json').read_text())
    db=json.loads((src/'data/data.json').read_text())
    refs={v['id']:db[v['id']]['conversations'][1]['value'] for v in inputs if v['role']=='eval'}
    labels={k:full(v) for k,v in refs.items()}
    out=score(src)
    groups={}
    each={}
    for arm,details in out['results'].items():
        counts={}
        each[arm]={}
        for when in ('acquired','final'):
            call_by_task=[]
            causes=Counter()
            repeat=Counter()
            missed=[]
            extra=[]
            n_text=0
            calls=[]
            texts=[]
            flips=positions=0
            reused=0
            for t in range(4):
                tag=f'base{t}' if arm=='base' else f'{arm}{t if when=="acquired" else 3}_{t}'
                block=json.loads((root/(tag+'.json')).read_text())
                hit=[]
                wrong_form=0
                positive=0
                for d in block['responses']:
                    k=d['id']
                    right=compare(d['text'],refs[k])['correct']
                    if labels[k] is not None:
                        hit.append(right)
                        kind=reason(labels[k],full(d['text']))
                        assert (kind=='correct')==bool(right)
                        causes[kind]+=1
                        if len(labels[k])>1:
                            repeat[kind]+=1
                        calls.append(right)
                        wrong_form+=full(d['text']) is None
                    else:
                        positive+=full(d['text']) is not None
                        n_text+=right
                        texts.append(right)
                call_by_task.append([sum(hit),len(hit)])
                missed.append(wrong_form)
                extra.append(positive)
                flips+=block['flips']
                positions+=block['positions']
                reused+=int('reused' in block)
            assert sum(calls)+n_text==details[when]['total']['correct']
            each[arm][when]=calls
            counts[when]=dict(calls_by_task=call_by_task,calls_correct=sum(calls),n_calls=len(calls),
                   fallback_correct=n_text,n_fallback=len(texts),missing_call=sum(missed),
                   predicted_call_on_fallback=sum(extra),logit_changes=flips,hook_rows=positions,
                   reused_blocks=reused,call_outcomes=dict(causes),multiple_calls=dict(repeat))
        old=sum(v[1] for v in counts['acquired']['calls_by_task'][:3])
        counts['old_call_change']=paired(each[arm]['final'][:old],each[arm]['acquired'][:old])
        counts['call_gain_at_fit']=paired(each[arm]['acquired'],each['base']['final'])
        counts['call_gain_final']=paired(each[arm]['final'],each['base']['final'])
        transitions=Counter()
        for frozen,learned,final in zip(each['base']['final'][:old],each[arm]['acquired'][:old],each[arm]['final'][:old]):
            transitions[f"{frozen}{learned}{final}"]+=1
        counts['old_calls_frozen_acquired_final']=dict(sorted(transitions.items()))
        groups[arm]=counts
    contrasts={}
    for pair in out['paired']:
        a,b=pair.split('-')
        contrasts[pair]=paired(each[a]['final'],each[b]['final'])
    overlap=Counter()
    lost_structure=Counter()
    if 'ujoint' in each:
        for code in zip(*(each[name]['final'] for name in ['base','useq','ufast','ujoint'])):
            overlap[''.join(str(int(bit)) for bit in code)]+=1
        for t in range(4):
            def predictions(name):
                data=json.loads((root/f'{name}3_{t}.json').read_text())['responses']
                return {r['id']:full(r['text']) for r in data}
            fast,joint=predictions('ufast'),predictions('ujoint')
            for idx,v in fast.items():
                if labels[idx] is not None and labels[idx]==v and v!=joint[idx]:
                    count=f"{len(v)}_to_{len(joint[idx] or [])}"
                    lost_structure[count]+=1
    details={}
    for f in sorted(root.glob('step*.json')):
        record=json.loads(f.read_text())
        candidates=record.pop('candidates')
        record['n_candidates']=len(candidates)
        record['both_positive']=sum(v['R']>0 and v['P']>0 for v in candidates)
        record['selected_passing_both']=sum(v['used'] and v['R']>=0 and v['P']>1e-8 for v in candidates)
        details[f.stem]=record
    return dict(summary=out,by_reference=dict(arms=groups,paired_calls=contrasts,
                final_call_success_pattern_base_seq_fast_joint=dict(overlap),
                fast_correct_joint_wrong_counts=dict(lost_structure)),
                learning=details,sample=json.loads((src/'audit.json').read_text()),
                resources=json.loads((root/'telemetry.json').read_text()))


if __name__=='__main__':
    dest=Path(sys.argv[2])
    dest.mkdir(exist_ok=True,parents=True)
    for name,items in audit(Path(sys.argv[1])).items():
        (dest/(name+'.json')).write_text(json.dumps(items,indent=2,allow_nan=False)+'\n')
