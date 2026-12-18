"""Optional bounded activation calibration for the archived dual-head weights only.
No trainable parameters, new features, change to graph blocks or solver state.
"""
import math
JOIN=math.atanh(math.sqrt(.97))
SPAN=12.
BEND=1.5
C=math.tanh(BEND)

def direction(x):
    central=x.clamp(-JOIN,JOIN)
    return central.tanh()+(.03*SPAN)*((x-central)/SPAN).tanh()

def direction_slope(x):
    t=(x-x.clamp(-JOIN,JOIN))/SPAN
    return (1.-x.tanh().square()).clamp_min(.03)*(1.-t.tanh().square())

def scale(x):
    central=x.clamp(-BEND,BEND)
    t=x-central
    return central.tanh()+(1.-C*C)*t/(1.+(1.+C)*t.abs())

def scale_slope(x):
    t=(x.abs()-BEND).clamp_min(0.)
    return (1.-x.tanh().square()).clamp_min(1.-C*C)/(1.+(1.+C)*t).square()

# Exact unit bound and unit slope at the origin, with the same wide component.
WEIGHT=.03*SPAN
GAIN=.97/(1.-WEIGHT)
def unit_direction(x):
    return (1.-WEIGHT)*(GAIN*x).tanh()+WEIGHT*(x/SPAN).tanh()
def unit_slope(x):
    return .97*(1.-(GAIN*x).tanh().square())+.03*(1.-(x/SPAN).tanh().square())
