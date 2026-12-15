"""Two preregistered follow-ups. Reuse the identical replay estimator and record bias controls."""
import numpy as np
from runner import est
from forecast import factor,branch,loader,main,ARMS as ORIGINAL,SIMULATION

ARMS=ORIGINAL+['P0','F0','Z0','H0','R0','S0','Pc','Fc','Zc','Hc','Rc']


def adjust(cache,writes,probes,history):
    # Predictor slots in the final deployment. C in ORIGINAL already equals recalibrated S.
    bias=[est.calibrate(cache,writes[0],writes[k-1],probes)[2] for k in (2,3,5,6,7)]
    now=np.asarray([bias[2],*bias])
    frozen=history[0][:6] if history else now
    return np.concatenate([frozen,now[:5]])


adjust.slots=np.array([1,2,3,5,6,7,1,2,3,5,6])


def study(job):
    main(job=job,arms=ARMS,reference=7,factor=factor,threshold=True,starter=branch,loader=loader,adjust=adjust)
    print('simulation_seconds_steps',round(SIMULATION[0],3),SIMULATION[1],flush=True)
