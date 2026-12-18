"""Normal FB contact, one persistent slot. Contrast fixed prior and recovered prior."""
import numpy as np
import math
from pathlib import Path
s=next(Path('..').glob('fb-potential.*/verify.py')).read_text()
exec(s[s.index('def normal('):s.index('def energy(')])
exec(s[s.index('def frozen('):s.index('errs=[]')])
def local(g,L):
    return frozen([0.,0.,g,0.,0.,L,.001,.001,0.,.001,.0001])
g0=-5e-5
old=local(g0,1.)
def recover(d):return max(0.,old([0,0,g0+d])[1])
d=1e-5
z=g0+d
L=recover(d)
def M(g,l):return local(g,l)([0,0,g])[0]
def diff(fn,x,h):return (fn(x+h)-fn(x-h))/(2*h)
for eps in (1e-8,1e-9,1e-10):
    fixed=diff(lambda g:local(z,L)([0,0,g])[0],z,eps)
    post=diff(lambda g:M(g,L),z,eps)
    via=diff(lambda l:M(z,l),L,1e-6)*diff(recover,d,eps)
    total=diff(lambda u:M(g0+u,recover(u)),d,eps)
    print(eps,L,fixed,post,via,total)
    assert abs(post+via-total)<1e-6
