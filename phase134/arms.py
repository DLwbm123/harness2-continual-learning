"""Readout order, evaluation widths and selection columns fixed before scoring."""
ARMS=("base","pairs","step","soft","replay","unprojected","pairs_r0","pairs_r1",
      "step_r0","step_r1","once_pairs","once_step")
MASKS=(6,9,10)
FRESH=(64,64,16,9,32)
MATCHED=(32,32,32,32,32,24,24,16)
REG=.01
STEP_CAP=.10
