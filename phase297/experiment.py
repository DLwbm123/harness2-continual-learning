"""Bounded serial stages for the two-stage retail stream."""
from device import HERE, OUT, PRIVATE, read, write, event
from adaptation import Active
from lessons import collect, layout, PREV, PAIR, prefix_tree
from opening import FixedRunner
from interactions import Runner


class Session(FixedRunner):
    starts=None

    def generate(self, **kwargs):
        if self.starts is None:
            return Runner.generate(self,**kwargs)
        return super().generate(**kwargs)


def main():
    mode=int((HERE/'mode').read_text())
    assert mode in (0,1)
    groups=read(PREV/'output/allocation.json')
    layout(groups)
    e=Active()
    r=Session(e,groups)
    tree,where=prefix_tree(e.tokenizer,r.schemas)
    event('tree',nodes=len(tree),arity=list(map(len,tree.values())),dim=e.dim)
    if mode==0:
        rows,bank=collect(r,tree,where)
        write(OUT/'done0.json',dict(complete=True,cases=len(bank),positions=len(rows)))
    else:
        assert read(OUT/'done0.json')['complete']
        from evaluate import compare
        compare(r,tree,where)
    event('done',mode=mode)


if __name__=='__main__':
    main()
