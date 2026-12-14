"""Arm indices, pool sizes, and prespecified paired contrasts."""
BLIND=("base","pair","prior_rule","matched_pair","matched_rule","neutral","link","observed")
SUP=("gt_pair","gt_neutral","gt_link")
NAMES=BLIND+SUP
NEW=(5,4,4,4,4,3,3,2,2,1,1,1)
TEST=(22,)*10
POOLS=dict(second=TEST,fresh=(14,14,12,12,11,9,9,8),new=NEW,prior=(37,28,23,21,21,20,18,16),
           extra=(70,),same=(64,64,16,9,32),
           final=(32,32,32,32,32,24,24,16),post=(32,32,32,32,32,24,24,16))
COMPARISONS=(("link","base"),("link","matched_pair"),("link","neutral"),("link","matched_rule"),
             ("link","pair"),("link","prior_rule"),("observed","base"),("gt_link","base"),
             ("gt_link","gt_pair"),("gt_link","gt_neutral"),("gt_link","link"))
