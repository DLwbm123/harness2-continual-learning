"""Optional interface audit before training. Check only the earlier training pool, with no new calls.
A diagnostic, never an input to the learner. No state or token IDs are written out.
"""
from pathlib import Path
from collections import Counter
from copy import deepcopy
from tokenizers import Tokenizer
from common import load
from review import Memory,package
from effects import harvest
from decide import nominate
from rules import decision

def compare(root):
    root=Path(root)
    split=load(root/'sets.json')['A']
    out=root/'output'
    tok=Tokenizer.from_file('model/tokenizer.json')
    mem=Memory()
    stats=Counter()
    for j in range(6):
        groups=[load(out/f'A{j}.{side}.orig')['rows'] for side in (0,1)]
        records=[]
        if j:
            original=[x for x in load(out/f'{j}.0.prior') if x['role']=='A']
            records=[x for x in load(out/f'{j}.0.coded') if x['role']=='A']
            items=[c for i,rows in enumerate(groups) for c in
                   nominate(mem,rows,split[j][i*2:i*2+2],tok,'A',j,i)]
            for c,src,obs in zip(items,original,records,strict=True):
                r=c['rec']
                extra=r.pop('verdict')
                r.update(extra)
                assert all(r[k]==src[k] for k in ['stage','scene','idx','cell'])
                for x in 'USK':
                    assert c['commands'][r['policy'][x]]==src['commands'][src['policy'][x]]
                for x in 'SK':
                    assert src['verdict'][x]==r['verdict'][x]
                    assert abs(src['margin'][x]-r['margin'][x])<1.e-12
                r['o']=[obs['o'][src['commands'].index(a)] for a in c['commands']]
                stats['same_choices_and_signs']+=1
                for arm in ('2','3'):
                    opt=decision(arm,r)
                    if opt['reason']=='taught':
                        result=package(c,r,opt,tok)
                        assert result['scene']==src['scene']
                        stats['command_pair_checks']+=1
        # 322b has two batches rather than one. Feed both to check equivalence at the next family.
        mem.update(groups[0],split[j][:2],[dict(r,cell_key=r['group']) for r in records],tok)
        mem.bank.add(harvest(groups[1],split[j][2:],tok))
        if not j:mem.fixed=deepcopy(mem.bank)
    assert min(stats['same_choices_and_signs'],stats['command_pair_checks'])>0
    print(dict(stats))

if __name__=='__main__':
    import sys
    compare(sys.argv[1])
