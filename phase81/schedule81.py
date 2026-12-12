"""Indices for the two paired order reversals."""
from pathlib import Path
import sys
HERE=Path(__file__).resolve().parent
ROOT=HERE.parent
sys.path.insert(1,str(ROOT/("phase80" if (ROOT/"phase80").is_dir() else "trial80")))
from setup80 import SEEDS,corpus,stream,SIZE,WORLDS,stage

FLOWS=(800,801,804,805)
ARMS=("reuse_all","reuse_single","isolate_single","isolate_all")


def order(seed):
    return ARMS[::-1] if seed%2 else ARMS


def verify(ids,outputs,layout,tokens,positions,reuse):
    assert [o.prompt_token_ids for o in outputs]==ids
    lookup={o.request_id:i for i,o in enumerate(outputs)}
    assert len(lookup)==len(ids)==len(layout)
    count=0
    detail=[]
    seen=set()
    inverse=[None]*len(ids)
    for loc,(req,offset,length) in enumerate(layout):
        i=lookup[req]
        inverse[i]=loc
        x,o=ids[i],outputs[i]
        assert req==o.request_id and req not in seen
        seen.add(req)
        assert o.num_cached_tokens==offset and 0<=offset<len(x)
        assert reuse or not offset
        assert length==len(x)-offset and length>0
        j=count+length
        assert x[offset:]==tokens[count:j]
        assert positions[count:j]==list(range(offset,len(x)))
        detail.append([len(x),offset])
        count=j
    assert count==len(tokens)==len(positions)
    assert all(i is not None for i in inverse)
    return [detail[i] for i in inverse],inverse
