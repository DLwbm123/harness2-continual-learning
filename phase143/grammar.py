"""Map a weak correction into a typed relation and render minimal contrasts.

Only schemas of learning operations are in the lexicon. No protected examples or
test-time domain words are needed. The compiler never receives evaluation schemas.
"""
from itertools import permutations
from typing import NamedTuple

# Canonical roles, coarse types and linguistic realization are design choices.
CODE={
    "city":"area","city_of_event":"area","origin_city":"start","from_location":"start",
    "destination_city":"end","to_location":"end","departure_date":"leave",
    "leaving_date":"leave","return_date":"return","date":"day","event_name":"title",
    "category":"genre","event_type":"genre","number_of_seats":"count",
    "number_of_tickets":"count","airlines":"carrier"}
TYPE=dict(area="place",start="place",end="place",leave="time",day="time",return_="time",
          title="entity",genre="category",count="quantity",carrier="entity")
TYPE["return"]=TYPE.pop("return_")
ASK={
    "area":"which city should I check","start":"where will you start",
    "end":"where are you headed","leave":"when will you leave",
    "return":"when are you coming back","day":"what day are you considering",
    "title":"which event are you after","genre":"what kind of event would you like",
    "count":"how many tickets will you need","carrier":"which airline do you prefer"}
FILL={
    "area":("Madison","Denver","Austin","Portland"),
    "start":("Phoenix","Tucson","Tampa","Boston"),
    "end":("Seattle","Oakland","Atlanta","Dallas"),
    "leave":("Monday","Tuesday","March 9th","April 8th"),
    "return":("Friday","Sunday","March 15th","April 17th"),
    "day":("Wednesday","Saturday","the 12th","the 21st"),
    "title":("the Harbor Jazz Festival","the Tigers vs Panthers game","the River Run","the Spring Expo"),
    "genre":("concert","sports","music","comedy"),
    "count":("two","three","four","five"),
    "carrier":("United","Delta","JetBlue","Alaska Airlines")}
SAY={
    "area":("Look in {}","It should be around {}"),
    "start":("I am starting from {}","My trip begins in {}"),
    "end":("I'm going to {}","My destination is {}"),
    "leave":("I'll head out on {}","I want to leave on {}"),
    "return":("I'll come back on {}","The return trip is on {}"),
    "day":("I'd like to go on {}","{} would be a good day"),
    "title":("I want to see {}","I'm interested in {}"),
    "genre":("I'm looking for {} events","I prefer {} events"),
    "count":("I need {} tickets","There will be {} of us"),
    "carrier":("I'd like to fly with {}","I prefer {} for this flight")}
REQUEST={
    "FindEvents":("I'd like to find an event.","Could you look up some events for me?"),
    "GetEventDates":("I need the dates of an event.","Can you check when an event is on?"),
    "BuyEventTickets":("I want to buy tickets to an event.","Please help me book some event tickets."),
    "SearchOnewayFlight":("I'm looking for a one-way flight.","Find me a flight, one way please."),
    "SearchRoundtripFlights":("I need a round trip flight.","Can you check round trip fares for me?"),
    "ReserveOnewayFlight":("Please book a one-way flight.","I want a reservation for a one-way trip by air."),
    "FindBus":("I need to catch a bus.","Could you help me find a bus?")}


class Rule(NamedTuple):
    role: str
    supplied: int
    follow: bool
    asked: tuple
    given: tuple


def extract(schema,field,y,follow,asked,given):
    roles=[CODE[f[0]] for f in schema["fields"]]
    assert y in (0,1) and len(set(roles))==len(roles)==len(asked)==len(given)
    return Rule(roles[field],int(y),bool(follow),
                tuple(r for r,a in zip(roles,asked) if a),
                tuple(r for i,(r,a) in enumerate(zip(roles,given)) if a and i!=field))


def destinations(tasks,src,intervening):
    assert len(intervening)==3 and src not in intervening
    def different(i):
        b=tasks[i]
        a=tasks[src]
        return (b["service"].split("_")[0]!=a["service"].split("_")[0],
                b["service"]!=a["service"],b["intent"]!=a["intent"])
    return sorted(intervening,key=different,reverse=True)[:2]


def bind(rule,bundle,seed):
    roles=[CODE[f[0]] for f in bundle["fields"]]
    # Preserve the queried role, then other evidence, then the assistant's questions.
    source=list(dict.fromkeys([rule.role,*rule.given,*rule.asked]))[:len(roles)]
    rotated=roles[seed%len(roles):]+roles[:seed%len(roles)]
    def rank(perm):
        return tuple((s==t,TYPE[s]==TYPE[t]) for s,t in zip(source,perm))
    names=max(permutations(rotated,len(source)),key=rank)
    m=dict(zip(source,names))
    target=m[rule.role]
    ask=[m[a] for a in rule.asked if a in m]
    other=[m[g] for g in rule.given if g in m]
    assert target not in other
    return roles,target,ask,other


def pair(rule,bundle,seed,style,generic=False):
    roles,target,asked,other=bind(rule,bundle,seed)
    if generic:
        asked,other=[],[]
    previous=""
    if rule.follow and not generic:
        if asked:
            words=" and ".join(ASK[r] for r in asked)
            previous=(words[0].upper()+words[1:]+"?" if style==0 else "Sure, "+words+"?")
        else:
            previous=("Anything else?","Could you give me a little more information?")[style]
    def sentence(present):
        parts=[REQUEST[bundle["intent"]][style]] if not previous else []
        for r in present:
            variant=seed%4
            parts.append(SAY[r][style].format(FILL[r][variant])+".")
        return previous," ".join(parts) if parts else ("I'm still thinking.","I'm not sure yet.")[style]
    # If a positive correction leaves a different role absent, change the question
    # rather than the reply. Otherwise add/remove a single clause for the target.
    supplied=([target]+other if style else other+[target])
    absent=[r for r in roles if r not in supplied]
    flip=bool(rule.supplied and absent)
    foil=max(absent,key=lambda x:TYPE[x]==TYPE[target]) if flip else target
    yes=sentence(supplied)
    no=yes if flip else sentence(other)
    assert (target,yes)!=(foil,no)
    return [(roles.index(foil),*no),(roles.index(target),*yes)],dict(
        follow=bool(previous),others=len(other),swap=flip,match=TYPE[target]==TYPE[rule.role],
        same_role=target==rule.role)
