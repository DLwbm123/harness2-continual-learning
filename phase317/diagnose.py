"""Post hoc numerical audit. Only after both training streams are sealed.
No simulator, task outcomes or training intervention. Emit only aggregate differences."""
from pathlib import Path
import json
from common import OUT,load,tag
from rules import CONTEXTS,empty,learn,switches

def first():
    import torch
    parts=[torch.load(OUT/f'entry{k}.1/state.pt',map_location='cpu',weights_only=True) for k in '57']
    assert all(len(p)==32 for p in parts)
    outputs={}
    for j,letter in enumerate('AB'):
        x,y=[torch.cat([b.reshape(-1) for b in s[j::2]]).double() for s in parts]
        outputs[letter]=dict(size=x.numel(),relative=float((x-y).norm()/x.norm()),
                         cosine=float(torch.cosine_similarity(x,y,dim=0)),opposite=int(((x*y)<0).sum()))
    return outputs

def compare(tokens,level):
    def get(slot):
        key=tag(slot if level else '5',level)
        log=load(OUT/(key+'.sample'))
        rows=load(OUT/(key+'.rows'))
        by={(v['i'],v['t']):v for v in rows}
        assert len(rows)==len(by)==log['stats']['eligible']
        return by,log
    def prompt(row):return row['ids'][:row['start']]
    def action(row):
        return tokens.decode(row['ids'][row['start']+row['first']:],skip_special_tokens=False).strip()
    left,a=get('5')
    right,b=get('7')
    aligned=sorted(left.keys()&right.keys())
    same=[i for i in aligned if prompt(left[i])==prompt(right[i])]
    different=[i for i in aligned if action(left[i])!=action(right[i])]
    masks=b['rule']['enabled']
    assert all(a['rule']['enabled'].values()) and set(masks)==set(CONTEXTS)
    return dict(stage=level+1,distinct_switches=not all(masks.values()),
                H_suppressed_changes=sum(e['changed'] and not e['used'] for e in b['events']),
                F_changes_in_disabled_context=sum(e['changed'] and not masks[e['context']] for e in a['events']),
                same_turn=len(aligned),missing_one=len(left.keys()^right.keys()),identical_prompts=len(same),
                changes_on_identical_prompts=sum(i in different for i in same),
                changes_at_same_turn=len(different),
                changed_paths=len({i[0] for i in different}))

def feedback(slot):
    """Assess support on the observed history only, with no extrapolated task scores."""
    all_rows=[]
    support=[]
    for j in range(6):
        k=slot if j else '5'
        rows=load(OUT/f'{k}.{j}.sample')['events']
        examples=[dict(e,scene=2*j+e['scene']) for e in rows]
        all_rows.extend(examples)
        uncensored=[e for e in all_rows if not e['censored']]
        ids=sorted({e['scene'] for e in all_rows})
        def decision(items):
            return switches(learn(empty(),items),False)
        full=decision(all_rows)
        variants=[decision([e for e in all_rows if e['scene']!=idx]) for idx in ids]
        support.append(dict(stage=j+1,scenes=len(ids),would_enable=full,
             leaving_out_censored=decision(uncensored),
             scene_removals_that_change_switch=sum(m!=full for m in variants)))
    ties=[e for e in all_rows if abs(e['delta'])<1.e-9]
    return dict(events=len(all_rows),no_change=sum(not e['changed'] for e in all_rows),
                better=sum(e['delta']>1.e-9 for e in all_rows),
                worse=sum(e['delta']<-1.e-9 for e in all_rows),
                informative_scenes=len({e['scene'] for e in all_rows if abs(e['delta'])>=1.e-9}),
                ties=len(ties),ties_after_change=sum(e['changed'] for e in ties),
                changed_ties_neither_progressed=sum(e['changed'] and e['original']==e['revised']==0 for e in ties),
                support=support)

def main():
    from tokenizers import Tokenizer
    assert all((OUT/(s+'.trained')).exists() for s in '57')
    tokens=Tokenizer.from_file('model/tokenizer.json')
    print(json.dumps(dict(first=first(),stages=[compare(tokens,j) for j in range(6)],
                     feedback={label:feedback(k) for label,k in [('F','5'),('H','7')]}),allow_nan=False))

if __name__=='__main__':main()
