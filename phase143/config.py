"""Order of policies, dimensions and pre-specified contrasts."""
BLIND=("base","pair","same_rule","generic","rule")
SUP=("gt_pair","gt_fixed","gt_rule")
NAMES=BLIND+SUP
NEW=(5,4,4,4,4,3,3,2,2,1,1,1)
POOLS=dict(fresh=(14,14,12,12,11,9,9,8),new=NEW,prior=(37,28,23,21,21,20,18,16),
           extra=(70,),same=(64,64,16,9,32),
           final=(32,32,32,32,32,24,24,16),post=(32,32,32,32,32,24,24,16))
COMPARISONS=(("rule","base"),("rule","pair"),("rule","same_rule"),("rule","generic"),
             ("gt_rule","base"),("gt_rule","gt_pair"),("gt_fixed","gt_pair"),
             ("gt_rule","gt_fixed"),("gt_rule","rule"),("pair","base"),("gt_pair","base"))
