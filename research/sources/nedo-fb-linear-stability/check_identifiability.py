"""CPU float64 checks. Fixed targets and a reparameterized single sample are distinct."""
import numpy as np
rng=np.random.default_rng(317)
S=rng.normal(size=(64,3,8))
k=rng.normal(size=8)
k=k/np.linalg.norm(k)
beta=.6
v=rng.normal(size=3)
e=v-S@k
step=lambda b,t: S+b*(t-S@k)[:,:,None]*k
result=step(beta,v)
assert np.allclose(v-result@k,(1-beta)*e,atol=1.e-12)
bp=.2
vp=S[0]@k+beta/bp*e[0]
other=step(bp,vp)
assert np.allclose(other[0],result[0])
assert not np.allclose(other[1:],result[1:])
# One scalar multiplier for erasing and writing. A changed multiplier changes
# the linear operator on other previous states, even with an adjusted target.
print('Delta residual error',np.max(np.abs(v-result@k-(1-beta)*e)))
print('Equivalent on one state, max error',np.max(np.abs(other[0]-result[0])))
print('Changed map, median error on other states',np.median(np.linalg.norm(other[1:]-result[1:],axis=(1,2))))
A=rng.normal(size=(8,8))
A=A.T@A+np.eye(8)
r=rng.normal(size=8)
p=rng.normal(size=8)
d=lambda p:p*(p@r)/(p@A@p)
assert all(np.allclose(d(a*p),d(p)) for a in (.01,10,1.e4))
print('Quadratic line update equality',np.max(np.abs(d(10*p)-d(p))))
# Independently gated GDN-2 retains the local write-product symmetry.
w=rng.uniform(.2,.8,3)
erase=rng.uniform(.1,.9,8)
gdn=lambda w,v:S+(w*v-S@(erase*k))[:,:,None]*k
assert np.allclose(gdn(w,v),gdn(w/2,v*2))
print('GDN2 write symmetry',np.max(abs(gdn(w,v)-gdn(w/2,2*v))))
