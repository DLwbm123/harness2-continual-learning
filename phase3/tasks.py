"""Synthetic streams. Evaluator-only definitions never enter the editor prompt."""
import random

# For each task the first four requests are adaptation variants; the last six
# are reserved for frozen evaluation. The solver sees only the actual request.
DOMAINS = {
    "ledger": ("amount", ["cleared","pending","void"], [
        ("sum","cleared","any","Sum the cleared entries.|Give the net of cleared transactions.|Total the settled transactions.|Net the finalized amounts.|What is the cleared balance?|Add only amounts marked cleared.|Compute net settled activity.|How much has finalized on the books?|Give the balance after settlement.|Exclude pending and void entries and net the rest."),
        ("sum","pending","any","Sum the pending entries.|Net the pending charges.|Add amounts awaiting settlement.|Total the unsettled entries.|What is the pending balance?|Net transactions still pending.|How much awaits settlement?|Combine the unsettled amounts.|Net entries that have yet to clear.|Exclude cleared and void entries and sum the rest."),
        ("sum","*","positive","Add incoming credits across all statuses.|Total all positive amounts.|Sum incoming funds without debits.|Report gross inflow.|How much money came in across every status?|Total the credits, excluding debits.|Give the gross receipts.|Sum amounts above zero regardless of status.|What was the cash inflow?|Count every positive amount toward the total."),
        ("abs_sum","*","negative","Report gross outflow as a positive figure.|Total outgoing debits in absolute terms.|Give the magnitude of negative amounts.|Compute total money spent without netting credits.|How much went out, expressed positively?|Add debits at their absolute values.|Report the size of all withdrawals.|Give total spending as a positive number.|Sum the magnitudes of entries below zero.|What was gross expenditure across statuses?")
    ]),
    "warehouse": ("units", ["received","shipped","damaged"], [
        ("sum","damaged","any","Total the damaged units.|Sum units marked damaged.|Add the quantities of damaged stock.|How many units were damaged?|Report the volume of damaged goods.|What quantity was spoiled (damaged)?|Sum all units removed for damage.|Give the damaged-stock total.|How much stock was damaged?|Calculate unit loss from damage."),
        ("count","shipped","any","Count shipped records.|How many shipment rows are there?|Report the number of dispatched lots.|Count the outbound lots.|How many records were shipped?|Give the shipment count, irrespective of size.|How many lots went out?|Count dispatch entries.|What is the number of outbound records?|Count rows tagged shipped."),
        ("max","received","any","Largest received lot in units?|Give the maximum size of a received lot.|Find the biggest inbound delivery.|What was the peak incoming lot size?|Maximum units in one receipt?|Size of the largest received batch?|Give the single largest intake.|Find the biggest incoming delivery.|Peak quantity in any received row?|What is the highest inbound lot quantity?"),
        ("sum","shipped","any","Sum units in shipped records.|How many units were dispatched?|Give total outbound quantity.|Add the sizes of the shipments.|How many units were shipped in total?|What volume left the warehouse?|Total the units sent out.|Give the aggregate shipped quantity.|How much inventory was dispatched?|Sum outbound units across all lots.")
    ]),
    "support": ("minutes", ["open","resolved","escalated"], [
        ("count","open","any","Count currently open cases.|Give the number of open tickets.|How many cases remain open?|Count unresolved tickets marked open.|How many tickets are still open?|What is the open-case count?|Count records in open status.|Number of cases awaiting resolution in open status?|Give the size of the open queue.|Count the open rows."),
        ("sum","escalated","any","Sum minutes on escalated tickets.|Give total escalated handling time.|Total the time for escalations.|How many minutes went to escalated cases?|How much time went into escalations?|Add all minutes marked escalated.|Total duration of tickets sent to escalation.|Give aggregate escalated minutes.|Calculate time spent handling escalations.|Sum durations for escalated cases."),
        ("max","resolved","any","Longest resolved case in minutes?|Maximum duration among resolved cases?|Find the slowest closed ticket.|Give the largest duration of a resolved ticket.|Which duration was highest for a resolved case?|Report peak time among closed tickets.|Find the maximum resolved handling time.|How long was the longest finished case?|Give the slowest resolution time.|What is the largest recorded time for resolved tickets?"),
        ("mean","resolved","any","Average minutes for resolved tickets.|Find mean resolved handling time.|Give the average duration of closed cases.|Compute mean resolution time.|What is the typical duration of a resolved case, as a mean?|Calculate average time for finished tickets.|Report arithmetic mean among resolved rows.|How long did a closed ticket take on average?|Mean minutes per resolved case?|Give the average resolution duration.")
    ])
}

def cases(domain, seq, task, split, count):
    column, categories, tasks = DOMAINS[domain]
    op, kind, sign, phrases = tasks[task]
    choices = phrases.split("|")[:4] if split == "adapt" else phrases.split("|")[4:]
    rng = random.Random(f"v1:{domain}:{seq}:{task}:{split}")
    examples = []
    for j in range(count):
        rows = []
        for k in range(rng.randint(8,15)):
            value = rng.randint(1,999)
            if domain == "ledger" and k % 2:
                value = -value
            rows.append({"status":categories[k % len(categories)],column:value})
        rng.shuffle(rows)
        examples.append({"request":choices[(j + seq) % len(choices)],"rows":rows})
    return examples

def target(domain, task):
    op, kind, sign, _ = DOMAINS[domain][2][task]
    return [op, kind, sign]
