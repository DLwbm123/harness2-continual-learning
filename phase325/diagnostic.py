"""Supplementary per-pair diagnostic. No new selection or change to the primary comparison."""
from collections import Counter,defaultdict
from pathlib import Path
from math import fsum
import json
from compare import measure,allocate,sign,ARMS

def inspect(data):
    index={((r['scene'],r['rank']),r['h'],r['cmd']):r for r in data['follow']}
    by_available=defaultdict(Counter)
    raw=Counter()
    by_selection={k:Counter() for k in ARMS}
    for stage in data['history'][2:]:
        for q in stage['scenes']:
            rows=[entry for entry in stage['ranking'] if entry['key'][0]==q]
            w={k:allocate([r['scores'][k] for r in rows]) for k in ARMS}
            for i,item in enumerate(rows):
                pair={(h,k):index[tuple(item['key']),h,k] for h in (0,1) for k in (0,1)}
                y=measure(item,pair)
                x=item['available'][1]-item['available'][0]
                grp='different' if x else 'both_open' if item['available'][0] else 'both_closed'
                a,b=y['gain0'],y['gain1']
                signals=dict(n=1,**{k:y[k] for k in ('same','both_zero','one_zero','reverse','truncated')},
                            consistent_with_open=int(y['same'] and sign(a)==x),
                            opposed_to_open=int(y['same'] and sign(a)==-x),
                            both_favor_alternative=int(min(a,b)>0),both_favor_original=int(max(a,b)<0))
                raw.update(signals)
                by_available[grp].update(signals)
                for k in ARMS:
                    by_selection[k].update({z:r*w[k][i] for z,r in signals.items()})
    for entry in [raw,*by_available.values(),*by_selection.values()]:
        assert abs(fsum(entry[k] for k in ('same','both_zero','one_zero','reverse'))-entry['n'])<1.e-8
    assert raw['n']*4==len(index)
    return dict(all=raw,events=by_available,selected=by_selection)

if __name__=='__main__':
    folder=Path(__file__).resolve().parent/'recorded'
    z=inspect(json.loads((folder/'summary.json').read_text()))
    (folder/'diagnostic.json').write_text(json.dumps(z,allow_nan=False,indent=2)+'\n')
    print(z['all'],z['events'])
