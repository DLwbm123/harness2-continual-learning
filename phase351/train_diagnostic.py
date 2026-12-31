"""Post-training check of the actual signs in each on-policy batch. No model or labels loaded."""
from pathlib import Path
from statistics import mean
from collections import Counter
import json,math
from tokenizers import Tokenizer
from credits import attach,annotate
from extract import encode
from measure import TRAIN,training_data
from io328 import read,weights

def report():
    assert Path('sealed').exists()
    tok=Tokenizer.from_file('model/tokenizer.json')
    result={}
    for tag in TRAIN:
        result[tag]=[]
        for j in range(1,5):
            cfg=read(Path(weights(tag+str(j)))/'stats.json')
            episodes=read(training_data(tag,j))
            groups={q:[z for z in episodes if z['q']==q]for q in range(9)}
            parts={q:[attach(ep,tok)for ep in g]for q,g in groups.items()}
            rule='noF'if tag=='H'else'live'
            mode={'G':'off','L':'real','H':'real','S':'shuffle'}[tag]
            annotate(parts,mode,35113+j,rule)
            tally={k:Counter()for k in ('total','goal','ready','closed','wrong','other')}
            for q,gg in groups.items():
                r=[x['reward']for x in gg]
                sd=math.sqrt(mean((x-mean(r))**2 for x in r))
                for ep,trace in zip(gg,parts[q],strict=True):
                    adv=(ep['reward']-mean(r))/(sd+1.e-8)if sd>1.e-12 else 0.
                    valid=encode(ep,tok)[2]
                    for x,f in zip(trace,valid,strict=True):
                        if not x['aligned']:continue
                        a=adv/x['reply_total']
                        b=x['aux']/(x['rows']*x['length'])if x['length']else 0.
                        stats=dict(n=1,base_pos=int(a>1.e-10),local_nonzero=int(abs(x['aux'])>1.e-10),
                               local_pos=int(x['aux']>1.e-10),local_neg=int(x['aux']< -1.e-10),
                               net_pos=int(a+b>1.e-10),net_neg=int(a+b< -1.e-10))
                        tally['total'].update(stats)
                        for index,name in [(5,'goal'),(6,'ready'),(7,'closed'),(8,'wrong'),(10,'other')]:
                            if f[index]:tally[name].update(stats)
            assert tally['total']['local_nonzero']==cfg.get('nonzero',0)
            result[tag].append(tally)
    return result
if __name__=='__main__':print(json.dumps(report()))
