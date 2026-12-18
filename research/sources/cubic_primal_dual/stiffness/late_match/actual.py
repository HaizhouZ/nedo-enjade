import numpy as np,pandas as pd
width=1e-4
def law(p,l,q,w,a):
 if a:
  r=np.sqrt(1+4*a*q*np.maximum(0,p+q*l))
  return w*a*(2*np.maximum(0,p+q*l)/(1+r))**2, w*4*a*np.maximum(0,p+q*l)/(r*(1+r)), w*2*a/r**3, (p+q*l)<=0
 c=q*100; s=np.minimum(width,q*l);g=s-p;y=c*l
 r=np.hypot(g,y)
 assert (r>0).all()
 v=1-g/r;b=c*(1-y/r);phi=r-g-y
 d=1.01*b+q*v*v
 hard=phi-d*(width/q-l)-v*(width-s)>=0
 h=np.where(hard,s-width,s-q*l)
 den=d+np.where(hard,0,q*v)
 R=(phi+v*h)/den
 vp=y*y/r**3;bp=-c*y*g/r**3
 dp=1.01*bp+q*(2*v+(~hard))*vp
 grad=(v+vp*h-dp*R)/den
 vpp=3*vp*g/(r*r);bpp=c*y*(y*y-2*g*g)/r**5
 dpp=1.01*bpp+q*((2*v+(~hard))*vpp+2*vp*vp)
 dk=(vp+vpp*h-dpp*R-2*dp*grad)/den
 dk=np.where(l==0,0,dk)
 return w*(l+R),w*grad,w*dk,hard
def length(x):return np.sqrt(np.sum(x*x))
def rms(x):return length(x)/np.sqrt(len(x))

rows=[]
for frame in range(605,1200,10):
 t,p,l,q,w,fn,K,damp,ns=np.load('base%d.npy'%frame).astype('d').T
 for i,g in enumerate(['cloth','ball','ground']):
  mask=(p>1.e-6)&(t==i)&(w>.01)&(q>0)
  F,k,kp,hard=law(p[mask],l[mask],q[mask],w[mask],0)
  rows.append(dict(frame=frame,group=g,asm=np.median(K[mask]),asmrms=rms(K[mask]),kp50=np.median(abs(k)),kp90=np.quantile(abs(k),.9),krms=rms(k),kprms=rms(kp),neg=np.mean(k<0),err=length(fn[mask]-F)/length(fn[mask])))
x=pd.DataFrame(rows)
x.to_csv('native_derivative.csv',index=False)
print(x.groupby([x.frame%20,'group']).median().round(4).to_string())
