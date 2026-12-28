"""Checks only the run-level advance decision and previously allocated training/development IDs."""
from pathlib import Path
from itertools import combinations
from common import load,save

def materialize():
    expected={'both','spread','omit_one','censor','active','vs_K','vs_S','vs_U',
              'vs_E','vs_PE','vs_random','vs_OL'}
    release=load(Path('eligible.json'))
    assert release['pass_all'] is True and set(release['gate'])==expected
    assert all(v is True for v in release['gate'].values())
    original=load(Path('allocated.json'))
    assert set(original)==set('ABTVW')
    prior=load(Path('previous.json'))
    assert set(prior)==set('AB')
    ids=lambda q:[x.split('/')[0] for seq in q for x in seq]
    locations=lambda q:{int(x.split('-')[-1]) for x in ids(q)}
    blocks=list(original.values())+list(prior.values())
    assert sum(len(ids(x)) for x in blocks)==164
    assert len(set().union(*(set(ids(x)) for x in blocks)))==164
    for i in 'TVW':
        for j in original:
            if i!=j:assert not locations(original[i])&locations(original[j])
        assert not any(locations(original[i])&locations(q) for q in prior.values())
    for label,k,n in [('train','T',2),('dev','V',4)]:
        data=original[k]
        assert len(data)==6 and all(len(q)==n for q in data)
        assert all((Path('data/json_2.1.1/train')/p).is_file() for seq in data for p in seq)
        dst=Path(label+'.json')
        if dst.exists():assert load(dst)==data
        else:save(dst,data)
        print(label,len(ids(data)),len(locations(data)))

if __name__=='__main__':materialize()
