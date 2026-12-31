"""Anonymous training statistics. Does not inspect probe actions or outcomes."""
from pathlib import Path
from collections import Counter
def collect():
    from io328 import read,out
    data=read('cases.json')
    idx={(x['q'],tuple(s['act']for s in x['prefix'])):x['idx']for x in data}
    keys=set()
    for z in read('chosen.json'):
        if 'M'not in z['members']:continue
        hist=[]
        for u in z['path']:
            keys.add((idx[z['q'],tuple(hist)],u['act']))
            hist.append(u['act'])
    assert len(keys)==118
    verbs=[a.split()[0]for j,a in sorted(keys)]
    def group(code):
        if code=='go':return 'move_to'
        if code in ('put','move'):return 'put'
        if code=='take':return 'take'
        if code in ('open','close'):return 'door'
        return 'other'
    full=read(out('audit'))
    profiles={}
    for k,z in full.items():
        seq=[group(verbs[v[1]])for v in z['schedule']]
        assert seq.count('move_to')==z['movement']
        profiles[k]=seq
    assert profiles['Y']==profiles['T']
    return [group(x)for x in verbs]
def table(summary,codebook):
    audit=summary['audit']
    assert len(codebook)==118 and set(codebook)<={'move_to','take','put','door','other'}
    output={}
    def counts(values):return [values.count(a)for a in ['move_to','take','put','door','other']]
    allseq={}
    for k,x in audit.items():
        seq=allseq[k]=[codebook[t[1]]for t in x['schedule']]
        records=summary['fit'][k]
        n=records['commands']
        assert x['movement']==seq.count('move_to')
        output[k]=dict(first=counts(seq[:192]),accepted=counts(seq[:n]),planned=counts(seq),kl24=records['history'][23]['kl'])
    assert allseq['Y']==allseq['T']
    return output

if __name__=='__main__':
    import json
    base=Path(__file__).resolve().parent/'recorded'
    summary=json.loads((base/'summary.json').read_text())
    print(table(summary,json.loads((base/'verbs.json').read_text())))
