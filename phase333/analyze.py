"""Audit anonymous conditional and full-path panels."""
import json
from pathlib import Path
from panel import review,evaluate
def audit(r):
    for i,rows in enumerate(r['sampling']):
        print('attempts',len(rows),'delivered',sum(x['ok'] for x in rows))
        stats=r['updates'][i]
        print({k:stats[k] for k in ('rows','tokens','changed_tensors','updates','loss_before',
                                  'loss_after','kl_before','mean_kl','rejected')})
    a=review(r['dev'])
    assert a==r['review']
    print(a)
    if a['advance']:
        b=evaluate(r['full'],a)
        assert b==r['final']
        print(b)
    else:assert 'full' not in r
    print(r['resources'])
if __name__=='__main__':audit(json.loads(Path('recorded/summary.json').read_text()))
