"""Unseen phrasings are for evaluation only."""
from random import Random

OPS=("comment","rule","effective")
PARAPHRASE={
    "comment":("Has the register set a closing date for public comments on this item?",
               "Does the entry specify a day by which the public must send its feedback?",
               "Is there a comment cutoff date on file for this publication?"),
    "rule":("Select true for a Rule filing and false for a Proposed Rule filing.",
            "Is the official category of this item Rule? A proposed rule counts as false.",
            "Use true when this is filed as a rule and false when it is filed as a proposal."),
    "effective":("Is an effective date listed for this document?",
                 "Does the record specify a day when this action takes effect?",
                 "Does the register contain a date for the start of this action's effect?")
}


def test_plan(test):
    rng=Random(470)
    variants={k:{} for k in OPS}
    ids=sorted(x["id"] for x in test)
    for op in OPS:
        order=[n%3 for n in range(len(ids))]
        rng.shuffle(order)
        variants[op]=dict(zip(ids,order,strict=True))
    for r in test:
        for style in ("original","novel"):
            for k in OPS:
                yield r,k,style,(-1 if style=="original" else variants[k][r["id"]])
