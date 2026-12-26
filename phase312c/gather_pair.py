"""Validate the second fallback stream and export just paired, anonymous summaries."""
from pathlib import Path
import json
from gather import gather_cell,OUTPUT,KEYS,TAGS,read

def export(require_exit=True):
    start=int(Path('start').read_text())
    cutoff=int(Path('deadline').read_text())
    guard=[json.loads(row) for row in Path('resources.jsonl').read_text().splitlines()]
    end=guard[-1]
    peak=max(row['bytes'] for row in guard)
    assert 0<peak<39_000_000_000 and cutoff-start==47700
    if require_exit:
        assert Path('guard.exit').read_text().strip()=='0'
        assert all(x==0 for x in end['exit'].values())
        assert start<end['at']<cutoff
        for k in '57':assert start<float((OUTPUT/(k+'.done')).read_text())<cutoff
    cohort=read(Path('cohort.json'))
    assert len({p.split('/')[0] for d in cohort for k in ('fit','held','probe') for p in d[k]})==264
    assert '3129800+index' in Path('measure.py').read_text()
    result=dict(families=[x['family'] for x in cohort],tags=TAGS,columns=KEYS,
                cells={},warmup={},elapsed_s=round(end['at']-start,1),disk_peak_sampled=peak)
    for role in ('BDAT' if require_exit else 'BD'):
        assert start<float((OUTPUT/(role+'.ok')).read_text())<cutoff
        warm=read(OUTPUT/('warm'+role+'.json'))
        assert warm['joint'] and (warm['delta']<=.05 if role=='B' else warm['delta']>=1e-5)
        result['warmup'][role]=warm
        key=role+'G'
        assert len(list(OUTPUT.glob(key+'.*.json')))==11
        cell=gather_cell(key)
        assert len(cell['stage'])==6 and all(len(s)==14 for s in cell['stage'])
        result['cells'][key]=cell
    return result

if __name__=='__main__':print(json.dumps(export(),separators=(',',':'),allow_nan=False))
