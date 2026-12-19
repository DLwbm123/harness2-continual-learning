"""Independent scoring after generation exits. No imports into training."""
from decimal import Decimal
from pathlib import Path
from collections import Counter,defaultdict
from datetime import date
import json
import re
import unicodedata
import subprocess

HERE=Path(__file__).resolve().parent
R=HERE/'record'
O=HERE/'output'
MAIN=['seq','slow','fast','joint']
EXTRA=['current','random','similar']
DATE=re.compile(r'(\d{4})[-./年](\d{1,2})[-./月](\d{1,2})日?')
UNIT={'毫米汞柱':'mmhg','毫摩尔/升':'mmol/l','毫克':'mg','克':'g','毫升':'ml',
      '千克':'kg','公斤':'kg','厘米':'cm','毫米':'mm','小时':'h','分钟':'min','天':'d',
      '摄氏度':'°c','微摩尔/升':'μmol/l','毫克/分升':'mg/dl','次/分钟':'次/分'}
NUM=re.compile(r'([<>≤≥]?\d+(?:\.\d+)?(?:[-/:]\d+(?:\.\d+)?)*)'
               r'([a-z%μ°米毫升分秒钟时小天每晚次周日夜级多下克千公厘微摩尔汞柱摄氏度个片粒单位]'
               r'[a-z0-9%./μ°米毫升分秒钟时小天每晚次周日夜级多下克千公厘微摩尔汞柱摄氏度个片粒单位]*)?')


def read(p):
    return json.loads(p.read_text())


def lines(p):
    return [json.loads(s) for s in p.read_text().splitlines() if s]


def parse(s):
    s=unicodedata.normalize('NFKC',s).lower().strip(' \n\r\t\x60*。.,;!！"“”')
    s=re.sub(r'^(?:答案|日期|时间|数值|结果)(?:为|是|:)?\s*','',s)
    m=DATE.fullmatch(s.removesuffix(' 00:00:00'))
    if m:
        try:
            return 'date',date(*map(int,m.groups())).isoformat(),''
        except ValueError:
            return None
    if re.search(r'\d\s+\d',s):
        return None
    s=re.sub(r'[\s*]','',s)
    s=re.sub(r'[~—–−－至到]','-',s)
    s=re.sub(r'^(?:约为|大约|约|为)+','',s)
    m=NUM.fullmatch(s)
    if not m:
        return None
    val=re.sub(r'\d+(?:\.\d+)?',lambda x:format(Decimal(x[0]).normalize(),'f'),m[1])
    unit=m[2] or ''
    return 'quantity',val,UNIT.get(unit,unit)


def match(s,t):
    pred=parse(s)
    target=parse(t['value']+t['unit'])
    assert target and target[0]==t['kind']
    if pred is None or pred[:2]!=target[:2]:
        return 0,0
    explicit=(pred[2]==target[2])
    return int(explicit or not pred[2] or not target[2]),int(explicit)


def paired(test,control):
    assert len(test)==len(control)>0
    gains=sum(a>b for a,b in zip(test,control))
    losses=sum(a<b for a,b in zip(test,control))
    return dict(n=len(test),fixed=gains,broken=losses,delta=gains-losses,
                delta_pp=round(100*(gains-losses)/len(test),4))


def manifest():
    result={}
    for slot in ['early','late','new']:
        result['b_base_'+slot]=slot
        for arm in MAIN:
            result['f_'+arm+'_'+slot]=slot
            if slot!='new':
                result['m_'+arm+'_'+slot]=slot
    result.update({'f_'+arm+'_new':'new' for arm in EXTRA})
    return result


def evaluate():
    # Check stage, exit status and all locked item IDs before opening any reference.
    idx=max(int(p.name[3:]) for p in HERE.glob('pid*'))
    assert (HERE/f'exit{idx}').read_text().strip()=='0' and read(O/'done0.json')['complete']
    traces={k:{r['id']:r for r in v} for k,v in read(R/'trace.json').items()}
    assert set(traces['early'])==set(traces['late']) and len(traces['early'])==46
    assert len(traces['new'])==30
    assert set(traces['train']).isdisjoint(traces['early']) and len(traces['train'])==80
    batches={}
    hooks={}
    for name,slot in manifest().items():
        packet=read(R/(name+'.json'))
        arr=packet['responses']
        assert len(arr)==len(traces[slot]) and set(r['id'] for r in arr)==set(traces[slot])
        batches[name]={r['id']:r['text'] for r in arr}
        hooks[name]={k:packet.get(k) for k in ('flips','positions','nonzero','reuse')}
    from inputs import test_plan,source
    old,new=test_plan()
    _,p=source()
    panels={'early':old,'late':old,'new':new}
    used={v['id'] for v in old+new}
    references={v['key']:v for group in ('train','dev')
                for v in lines(p/'private'/group/'references.jsonl') if v['key'] in used}
    assert set(references)==used and len(used)==76
    coverage={}
    for k,rows in panels.items():
        hits=[]
        for r in rows:
            trace=traces[k][r['id']]
            visits={v['visit'] for v in references[r['id']]['evidence']}
            assert max(visits)<=trace['cut']
            hits.append(int(visits<=set(trace['visits'])))
        coverage[k]=hits
    performance={}
    correctness={}
    strict={}
    for name,k in manifest().items():
        rows=panels[k]
        pairs=[match(batches[name][r['id']],references[r['id']]['parsed']) for r in rows]
        a,b=map(list,zip(*pairs))
        correctness[name]=a
        strict[name]=b
        groups=defaultdict(list)
        per=defaultdict(list)
        for j,r in enumerate(rows):
            label=r['group']
            sub='history' if label in ('early','past') else 'update'
            groups[sub].append(a[j])
            groups[label].append(a[j])
            groups['retrieved' if coverage[k][j] else 'not_retrieved'].append(a[j])
            if k=='new' and sub=='update' and max(v['visit'] for v in references[r['id']]['evidence'])>40:
                groups['late_update'].append(a[j])
            per[r['person']].append(a[j])
        performance[name]=dict(correct=sum(a),n=len(a),strict=sum(b),
            acc=round(100*sum(a)/len(a),4),breakdown={g:[sum(v),len(v)] for g,v in groups.items()},
            people=sorted([[sum(values),len(values)] for values in per.values()]))
    def block(a,t,slot):
        return ('b_base' if a=='base' else t+'_'+a)+'_'+slot
    def transitions(values):
        change={}
        for arm in ['base']+MAIN:
            first,later,at40,end=[values[block(arm,t,slot)] for t,slot in
                                 [('m','early'),('m','late'),('f','early'),('f','late')]]
            change[arm]=dict(total=paired(end,first),history=paired(later,first),
                             learn_at_100=paired(end,later),learn_at_40=paired(at40,first),
                             history_after=paired(end,at40),
                             forgetting_pp=round(100*(sum(first)-sum(end))/len(first),4))
        return change
    contrasts={}
    for v,w in [('joint','seq'),('joint','base'),('joint','fast'),('slow','seq'),('fast','base'),
                ('fast','current'),('fast','random'),('fast','similar'),('seq','base')]:
        slots=['new'] if w in EXTRA else ['new','late']
        for k in slots:
            a,b=(block(arm,'f',k) for arm in (v,w))
            contrasts[v+'-'+w+'_'+k]=paired(correctness[a],correctness[b])
    common=[j for j in range(len(old)) if all(correctness[block(a,'m','early')][j]
                                               for a in ['base','seq','joint'])]
    common_loss={arm:sum(1-correctness[block(arm,'f','late')][j] for j in common) for arm in ['base']+MAIN}
    return dict(scores=performance,changes=transitions(correctness),strict_changes=transitions(strict),
                contrasts=contrasts,shared_start=dict(n=len(common),lost=common_loss),
                coverage={k:[sum(v),len(v)] for k,v in coverage.items()},
                visits_coverage_change=paired(coverage['late'],coverage['early']),hooks=hooks)


def system():
    roles=defaultdict(Counter)
    for item in lines(R/'usage.jsonl'):
        roles[item.pop('role')].update(item)
    attempts=[{'id':int(p.stem[3:]),'exit':int((HERE/('exit'+p.stem[3:])).read_text()),
               'end':int(p.stat().st_mtime)} for p in sorted(HERE.glob('run*.log'))]
    size=int(subprocess.check_output(['du','-s','-B1',str(HERE.name)],cwd=HERE.parent).split()[0])
    start=int((HERE/'start').read_text())
    return dict(elapsed=attempts[-1]['end']-start,attempts=attempts,usage=dict(roles),
                guard_max=max(v['bytes'] for v in lines(HERE/'increment.jsonl')),
                project_delta_max=max(v['used']-int((HERE/'baseline').read_text()) for v in lines(HERE/'storage.jsonl')),
                final_bytes=size)


if __name__=='__main__':
    result=evaluate()
    report=dict(summary=result,training=[read(O/f'learn{i}.json') for i in range(4)],resources=system())
    print(json.dumps(report,ensure_ascii=True,allow_nan=False))
