"""Post hoc aggregate diagnostics on sealed predictions, with no text export."""
from collections import Counter
from scoring import read,lines,parse,match,R,HERE,O
from inputs import source,test_plan
import json


def analyze():
    assert read(O/'done0.json')['complete'] and not int((HERE/f"exit{max(int(x.name[3:]) for x in HERE.glob('pid*'))}").read_text())
    _,p=source()
    old,new=test_plan()
    used={v['id'] for v in old+new}
    refs={v['key']:v for group in ('train','dev')
          for v in lines(p/'private'/group/'references.jsonl') if v['key'] in used}
    trace={k:{r['id']:set(r['visits']) for r in v} for k,v in read(R/'trace.json').items()}
    out={}
    for mode,rows,runs in (
            ('old',old,['b_base_early','m_seq_early','m_joint_early','m_seq_late','m_joint_late',
                        'f_seq_late','f_slow_late','f_fast_late','f_joint_late']),
            ('new',new,['b_base_new','f_seq_new','f_slow_new','f_current_new','f_random_new',
                        'f_similar_new','f_fast_new','f_joint_new'])):
        pred={name:{v['id']:v['text'] for v in read(R/(name+'.json'))['responses']} for name in runs}
        patterns=Counter()
        differing=Counter()
        for r in rows:
            key=r['id']
            ref=refs[key]['parsed']
            required={v['visit'] for v in refs[key]['evidence']}
            def status(name):
                value=pred[name][key]
                a,b=match(value,ref)
                if b:
                    return 'exact'
                if a:
                    return 'unit_omitted'
                if '不确定' in value:
                    return 'abstention'
                parsed=parse(value)
                if parsed is None:
                    return 'format_or_other'
                return 'wrong_value' if parsed[1]!=ref['value'] else 'other_unit'
            code=''.join(str(match(pred[name][key],ref)[0]) for name in runs)
            patterns[code]+=1
            if mode=='old':
                checks=[('initial',runs[1],runs[2]),('end',runs[5],runs[-1]),
                        ('seq_change',runs[1],runs[5]),('joint_change',runs[2],runs[-1])]
                slots=['early','late']
            else:
                checks=[('end',runs[1],runs[-1])]
                slots=['new']
            hits=''.join(str(int(required<=trace[slot][key])) for slot in slots)
            for label,x,y in checks:
                if match(pred[x][key],ref)[0]!=match(pred[y][key],ref)[0]:
                    differing['|'.join((label,ref['kind'],hits,status(x),status(y)))]+=1
        out[mode]=dict(order=runs,patterns=dict(patterns),transitions=dict(differing))
    return out


if __name__=='__main__':
    print(json.dumps(analyze()))
