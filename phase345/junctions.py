"""Training-side decomposition on the same states, without publishing prompts or actions."""
from collections import Counter
from pathlib import Path
import json

def group(x):
    held=None
    for step in x['prefix']:
        fields=step['act'].split()
        if fields[0]=='take':held=fields[1]
        if fields[0] in ('move','put'):held=None
    band='second' if x['side'] else 'first'
    if held==x['word']:return band+'_hold'
    if x['best'].split()[0]=='take':return band+'_take'
    return band+'_explore'

def analyze(root):
    def read(p):return json.loads((root/p).read_text())
    z=read('output/report.json')
    samples=read('cases.json')
    choices=read('output/raw.json')['replies']
    cmp={v['idx']:v for v in z['decision']['comparisons']}
    assert len(samples)==len(choices)==111
    by={}
    for name in sorted({group(v) for v in samples}):
        ii=[x['idx'] for x in samples if group(x)==name]
        prev=[(i,w) for i in ii for w in choices[i]]
        sx=[cmp[i] for i in ii if i in cmp]
        block=dict(states=len(ii),possible=len(sx),kept=sum(x['keep'] for x in sx),
            reverse=sum(x['reverse'] for x in sx),n=len(prev),agreed=sum(x['a']==samples[i]['best'] for i,x in prev),
            legal_path=sum(x['a'] in samples[i]['accepted'] for i,x in prev),invalid=sum(not x['a'] for i,x in prev))
        if 'checks' in z:
            for model,rows in z['checks'].items():
                assert all(rows[i]['idx']==i for i in ii)
                block[model]={field:sum(rows[i][field] for i in ii) for field in ('count','best','allowed','bad')}
                assert block[model]['count']==len(prev)
        by[name]=block
    assert sum(b['n'] for b in by.values())==z['decision']['choices']
    assert sum(b['kept'] for b in by.values())==z['decision']['retained']
    return by

if __name__=='__main__':print(json.dumps(analyze(Path('.'))))
