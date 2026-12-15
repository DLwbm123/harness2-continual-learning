"""Write once. Test inputs stay local until the final protocol is locked."""
from splitter import OUT,inventory,save,key,random


def build():
    seen=set()
    dev=None
    for part,specs,pool in inventory():
        choices={k:random.Random(210000+k).sample(g,len(g)) for k,g in sorted(pool.items()) if len(g)>=16}
        widths=[20,25] if part=='dev' else [24,24]
        aliases=['pilot','replica'] if part=='dev' else ['once','twice']
        assert len(choices)==(10 if part=='dev' else 20)
        assert min(map(len,choices.values()))>=sum(widths)
        ops={(specs[k]['service'],specs[k]['intent']) for k in choices}
        if part=='dev':
            dev=ops
        else:
            print('operations only in test vs development',len(ops-dev))
        start=0
        for w,name in zip(widths,aliases):
            panel={k:b[start:start+w] for k,b in choices.items()}
            start+=w
            for rows in panel.values():
                for *_,v in rows:
                    assert key(v) not in seen
                    seen.add(key(v))
            save(name,part,specs,panel)


if __name__=='__main__':
    build()
