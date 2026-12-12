"""Question variants, independent menu permutations and monthly groups."""
from collections import defaultdict
import random

OPS=("comment","rule","effective")
ASK={
"comment":(
    "Is there a final day on record for accepting public comments?",
    "Has a cutoff been recorded for submitting comments to the agency?",
    "Can you find a date in the entry for when the public feedback window shuts?",
    "Does the filing have a specified closing day for written responses from the public?",
    "Has the public comment closing date been entered in the register?",
    "Does this item carry a deadline for the public to weigh in?"),
"rule":(
    "Does this appear in the Rule category of the register?",
    "Is this a rule filing, excluding proposals?",
    "Was this item filed under Rules? Exclude items listed under Proposed Rules.",
    "Is this document categorized as a rule? Answer no for proposed rules.",
    "Is Rule the entry type assigned by the register?",
    "Does this publication belong to the rules section, excluding the proposal section?"),
"effective":(
    "Is a start date for the measure recorded for this item?",
    "Has a day been entered for the measure to become effective?",
    "Does the entry list when its provisions go into effect?",
    "Has the register recorded the effective day of this action?",
    "Is a date for entry into force on file for the document?",
    "Is there a date set for when this measure takes effect?")
}


def requests(rows):
    groups=defaultdict(list)
    for row in rows:
        groups[row["batch"]].append(row)
    assert all(len(g)==4 for g in groups.values())
    rng=random.Random(480)
    forms={k:[i%6 for i in range(len(groups))] for k in OPS}
    for v in forms.values():
        rng.shuffle(v)
    for i,(batch,docs) in enumerate(groups.items()):
        for k in OPS:
            menu=rng.sample(OPS,3)
            yield batch,docs,k,forms[k][i],menu
