import sys,torch as t
sys.path.insert(0,'../merit_unit')
from potential import work,response
t.set_default_dtype(t.float64)
o=t.tensor(1.);z=o*0;q=.01*o;mu=.6*o;L=1/mu;w=.1*o;gap=-q*L
def evalat(d,recover):
    prior=t.maximum(-o,-o-d/(1+2*q)) if recover else -o
    _,(val,fn,f,_,kn,k,_)=work(z,d,z,L,prior,z,gap,o,z,o,o,o,q,w,mu,z,z)
    bulk=-d+.5*d*d
    return prior,f,k,bulk+val,f-(-o+d)
for rec in [False,True]:
 for a in [0.,-.1,-.5,-.9,-.99,-1.]:
  d=t.tensor(a,requires_grad=True)
  l,f,k,M,r=evalat(d,rec)
  g=t.autograd.grad(M,d)[0]
  print(rec,a,*[round(u.item(),8) for u in [l,f,k,M,r,g]])
 d=t.linspace(0.,-1.,10001)
 y=evalat(d,rec)
 print('bulk minus integrated contact work',float(1.5-t.trapezoid(y[1],d)))
