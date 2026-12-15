"""Training-schema interventions. No evaluation schema, user records or hidden states."""
import json
from pathlib import Path

# Fit and check use separate names, utterances, values and turns.
SLOTS={
 'category':('kind of event','a jazz concert','a soccer game'),
 'city_of_event':('city of the event','Denver','Columbus'),
 'event_name':('performer','The Copper Orchestra','The Amber Quartet'),
 'number_of_seats':('number of tickets','three','four'),
 'date':('day of the event','Thursday','Saturday'),
 'origin_city':('point of departure','Madison','Phoenix'),
 'destination_city':('destination','Orlando','Chicago'),
 'departure_date':('day of departure','Wednesday','Monday'),
 'return_date':('day of return','Sunday','Friday'),
 'airlines':('airline','Delta','Alaska Airlines')
}
ALIASES={'event_type':'category','city':'city_of_event','number_of_tickets':'number_of_seats',
         'from_location':'origin_city','to_location':'destination_city','leaving_date':'departure_date'}
ACTIONS={'FindEvents':'look up events','GetEventDates':'find the schedule for a show',
         'SearchOnewayFlight':'look for a flight','SearchRoundtripFlights':'plan a round trip',
         'BuyEventTickets':'buy tickets for a show','FindBus':'look for a bus',
         'ReserveOnewayFlight':'reserve a flight'}
RIVAL={'origin_city':'destination_city','destination_city':'origin_city','departure_date':'return_date',
       'return_date':'departure_date','number_of_seats':'date','date':'number_of_seats'}


def variants(spec,field,u):
    names=[ALIASES.get(f[0],f[0]) for f in spec['fields']]
    role=ALIASES.get(field[0],field[0])
    k=RIVAL.get(role)
    if k not in names:
        k=names[(names.index(role)+1)%len(names)]
    label,*vs=SLOTS[role]
    other,*foils=SLOTS[k]
    val=vs[u]
    alt=foils[u]
    what=ACTIONS[spec['intent']]
    assert role!=k
    if u==0:
        raw=[
           ('How can I help?',f"I'd like to {what}. The {label} should be {val}.",
                              f"I'd like to {what}. The {other} should be {alt}."),
           (f"Can you specify the {label}?",f"Please put down {val}.","I'll decide later."),
           (f"Would {val} work for the {label}?","Yes, that suits me.","Wait, I haven't decided."),
           ("Anything to add?",f"Use {alt} as the {other} and {val} as the {label}.",
                              f"Use {alt} as the {other} and tell me my options for the {label}."),
           ("What did you have in mind?",f"Any {label} will do.",f"What choices are there for the {label}?"),
           ("What details do you have?",f"The {label} is {val}. The {other} is unknown.",
                      f"The {other} is {alt}. The {label} is unknown.")]
    else:
        raw=[
           ("What are you after today?",f"Can you help me {what}? I've picked {val} for the {label}.",
                      f"Can you help me {what}? I've picked {alt} for the {other}."),
           (f"What would you like as the {label}?",f"{val}, thanks.","Let me get back to you on that."),
           (f"I have {val} for the {label}. Is that right?","Correct, go ahead.","Hold off until I check."),
           ("How should I narrow this down?",f"For the {other}, {alt}. For the {label}, {val}.",
              f"For the {other}, {alt}. Could you suggest a {label}?"),
           ("Which preferences can you give me?",f"I have no preference regarding the {label}, pick any.",
              f"Let me know the available choices for the {label}."),
           ("Any more specifics?",f"Still unsure of the {other}, though my {label} will be {val}.",
             f"Still unsure of the {label}, though my {other} will be {alt}.")]
    return raw


def training_pairs(data,formatter):
    ids=sorted({b[0]['spec'] for group in data['groups'] for b in group})
    rows=[]
    texts=[]
    for index in ids:
        spec=data['specs'][index]
        for j,field in enumerate(spec['fields']):
            for u in [0,1]:
                for family,(assistant,yes,no) in enumerate(variants(spec,field,u)):
                    for y,line in ((1,yes),(0,no)):
                        rows.append((-7,index,j,u,family,y))
                        texts.append(formatter(spec,field,assistant,line))
    assert len(ids)==9 and len(texts)==len(rows)
    assert set(texts[0::24]).isdisjoint(texts[12::24])
    assert {t for t,r in zip(texts,rows) if r[3]==0}.isdisjoint(t for t,r in zip(texts,rows) if r[3]==1)
    return rows,texts
