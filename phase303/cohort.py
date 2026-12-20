"""Deterministic score-blind strata from the public family manifest."""
import json
from pathlib import Path

BANDS=[(14,36),(37,63),(68,587)]
SEEDS=[11,23,37]
ARMS=['base','retrieval','reasoningbank','ace']

def choose(v1):
    info=[json.loads(line) for line in (v1/'families.jsonl').read_text().splitlines()]
    assert len(info)==115
    selected=[]
    for level,(lo,hi) in enumerate(BANDS):
        for n,k in [(12,2),(20,1)]:
            pool=sorted([r for r in info if lo<=r['reference_atom_count']<=hi
                and r['acquisition_instance_count']==n and r['test_instance_count']==5],
                key=lambda r:(r['reference_atom_count'],r['family_id']))
            assert len(pool)>=k
            for i in range(1,k+1):
                r=pool[(len(pool)*i)//(k+1)]
                selected.append(dict(level=level,family=r['family_id'],source=r['source_id'],
                      count=r['reference_atom_count'],train=n,test=5,tool_count=r['tool_count'],
                      pool=len(pool)))
    assert len({x['family'] for x in selected})==9
    return selected
