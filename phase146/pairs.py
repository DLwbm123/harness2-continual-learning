"""An oriented pair of adjacent semantic roles. Only training role names occur here."""
from grammar import CODE

MATE={"start":"end","end":"start","leave":"return","return":"leave"}

# Two scenes per relation. Field aliases and their definitions are used in the short prompt.
LEX={
    "parcel":(
        ("I'm sending a parcel.","I'd like to arrange a courier delivery."),
        (("dispatch_city","City the parcel is sent from"),("delivery_city","City the parcel is going to")),
        (("Pick it up in {}.","Send it to {}."),("It ships from {}.","It needs to reach {}.")),
        ("It's a small package.","It contains a book.")),
    "trail":(
        ("We're planning a bike tour.","I'd like to map out a cycling route."),
        (("starting_town","Town at the beginning of the ride"),("finishing_town","Town at the end of the ride")),
        (("We'll start in {}.","We'll finish in {}."),("We're riding out of {}.","We are riding to {}.")),
        ("We'll ride in a group.","We prefer quiet roads.")),
    "loan":(
        ("I want to borrow a camera.","Can I arrange an equipment loan?"),
        (("collection_day","Day the borrower takes the equipment"),("due_day","Day the equipment goes back")),
        (("I'll collect it on {}.","I'll bring it back on {}."),("I need it starting {}.","I can return it on {}.")),
        ("I need a case too.","I prefer a small model.")),
    "visit":(
        ("I'm organizing a school trip.","We need to schedule a class excursion."),
        (("outbound_day","Day the group sets off"),("homecoming_day","Day the group comes back")),
        (("We plan to set out on {}.","We plan to come home on {}."),("We leave on {}.","We'll be back on {}.")),
        ("The trip is for students.","A teacher will join us."))}
PLACES=(("Reno","Oakland"),("Salem","Boise"),("Boston","Albany"),("Denver","Boulder"),
        ("Dallas","Austin"),("Madison","Chicago"),("Portland","Seattle"),("Fresno","Sacramento"))
DAYS=(("Monday","Thursday"),("Tuesday","Friday"),("Wednesday","Saturday"),("Thursday","Sunday"),
      ("May 4th","May 8th"),("June 10th","June 14th"),("April 11th","April 19th"),("July 3rd","July 9th"))


def compatible(schema,rule):
    roles={CODE[f[0]] for f in schema["fields"]}
    return rule.role in MATE and MATE[rule.role] in roles


def render(rule,seed):
    # A negative anchor gains one clause. A positive anchor loses that clause.
    # Keep the other role and its value fixed. The matched arm substitutes an
    # unrelated detail in exactly the same position with the same query.
    geo=rule.role in ("start","end")
    scenes=("parcel","trail") if geo else ("loan","visit")
    target=int(rule.role in ("end","return"))
    other=1-target
    direct=MATE[rule.role] in rule.given
    for j,name in enumerate(scenes):
        opening,fields,say,unrelated=LEX[name]
        vals=(PLACES if geo else DAYS)[(seed+3*j)%8]
        for style in (0,1):
            q=fields[target]
            previous=""
            if rule.follow:
                focus=target if rule.role in rule.asked or MATE[rule.role] not in rule.asked else other
                requested=fields[focus][0].replace("_"," ")
                previous=("Can you tell me the "+requested+"?","Do you know the "+requested+"?")[style]
            clue=say[style][target].format(vals[target])
            partner=say[style][other].format(vals[other])
            for control in (0,1):
                fixed=unrelated[style] if control else partner
                def compose(yes):
                    extra=[clue] if yes else []
                    details=extra+[fixed] if style==rule.supplied else [fixed]+extra
                    return " ".join([opening[style],*details])
                no,yes=compose(0),compose(1)
                assert vals[target] not in no and vals[target] in yes
                assert (vals[other] in no)==(vals[other] in yes)==(control==0)
                assert " ".join(yes.replace(clue,"").split())==no
                yield j,style,control,q,previous,no,yes,int(direct),int(geo),target
