"""Generate document batches and unseen, semantically equivalent user requests."""
import random
from collections import defaultdict

OPS=("comment","rule","effective")
ASK={
    "comment":(
        "Is the last day to receive comments specified in this record?",
        "Can you tell whether this item has a date by which comments must arrive?",
        "Has a date been logged for comments to close?",
        "Is a due date for public responses on the books for this document?",
        "Is a time limit with a closing date listed for commenting on this publication?",
        "Does the entry indicate a particular day for the end of its public comment period?",
        "Is there a recorded date after which public comments are no longer being accepted?",
        "Has the agency supplied a comments close date in the filing?"),
    "rule":(
        "Is this entry in the Rule class as opposed to the Proposed Rule class?",
        "Was the text published as a rule, with proposals excluded?",
        "Is the entry classified by the register as Rule? Skip proposed rule filings.",
        "Does the category say Rule, ignoring anything classified as Proposed Rule?",
        "Is the publication a Rule document, excluding proposed ones?",
        "Should this item go in the Rule column when separating rules from proposals?",
        "Is the item in the register's rules category, outside the proposed rules category?",
        "Is this entry assigned to the rule section instead of the section for proposed rules?"),
    "effective":(
        "Does the record specify the date on which this action comes into force?",
        "Is a date of effectiveness recorded for this entry?",
        "Is the date when this item becomes operative available in the register?",
        "Does the agency record say on which day the measure takes effect?",
        "Is the day this action begins to apply included in the entry?",
        "Can you find an effective date in the register record for the item?",
        "Does the filing give a specific date for the provisions to come into effect?",
        "Is a date on file for the action to become effective?")
}


def requests(rows):
    groups=defaultdict(list)
    for r in rows:
        groups[r["batch"]].append(r)
    assert len(groups)>=200 and all(len(g)==4 for g in groups.values())
    rng=random.Random(500)
    forms={k:[i%len(ASK[k]) for i in range(len(groups))] for k in OPS}
    for values in forms.values():
        rng.shuffle(values)
    for i,(batch,g) in enumerate(groups.items()):
        for k in OPS:
            yield batch,g,k,forms[k][i],rng.sample(OPS,len(OPS))
