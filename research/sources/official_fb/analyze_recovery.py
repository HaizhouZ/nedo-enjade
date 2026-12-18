import numpy as np
def dot(x,y):return (x*y).sum(1)
def get(j,t):
 a=dict(np.load(f'recovery/{j}_{t}.npz'))
 i=a['inp'];n=a['state'][:,4:7].astype(float)
 ids=i[:,:4].copy().view('i')
 x=(a['x'][ids.clip(min=0)].astype(float)*i[:,4:8,None]).sum(1)
 return {tuple(k):v for k,v in zip(a['keys'],zip(dot(x,n)-a['data'][:,15],dot(a['state'][:,:3],n).clip(min=0),a['c'],dot(i[:,8:11],n),a['state'][:,7]))}
def energy(g,l,c):
 rho=.01*c;w=.0001
 shift=np.minimum(w,rho*l);a=g+shift;b=c*l;r=np.hypot(a,b)
 A=np.where(a>0,(b/r)*(b/(r+a)),1-a/r)
 D=c*(1.01*(a/r)**2/(1+b/r)+.01*A*A)
 phi=np.where(a>0,-2*b*a/(r+a+b),a*(a/(r+b)-1))
 v=D*l+phi+A*shift
 p=np.where(rho*(v-A*w)>=D*w,(v-A*w)/D,v/(D+A*rho))
 psi=np.where(rho*p<=w,.5*rho*p*p,w*p-.5*w*w/rho)
 return ((phi+A*shift)*p-.5*D*(p-l)**2)/A-psi,p
allrows=[]
for j in [1,3,6,10,15]:
 d=[get(j,t) for t in ['pre','post','plus','minus']]
 keys=sorted(set.intersection(*(set(x) for x in d)))
 b=np.array([[x[k] for x in d] for k in keys],dtype=float)
 b=b[(b[:,1:,1]>1.e-6).all(1)&(b[:,1:,2]>0).all(1)&(b[:,1:,4]==1).all(1)]
 g,l,c,f,_=b[:,1].T
 E,p=energy(g,l,c)
 e=1e-5*l
 def m(x):return energy(g,x,c)[0]
 dl=(b[:,2,1]-b[:,3,1])/.02
 dg=(b[:,2,0]-b[:,3,0])/.02
 via=(m(l+e)-m(l-e))/(2*e)*dl
 old=-f*dg
 # Change the reference value only, preserving the fixed-multiplier force exactly.
 def ref(x):return energy(g*0,x,c)[0]
 alt=via-(ref(l+e)-ref(l-e))/(2*e)*dl
 print(j,len(keys),len(l),'normal error',np.quantile(abs(f-p),[.5,.99,1]),'work norms',*[np.linalg.norm(z) for z in [old,via,alt]],'sum',*[sum(z) for z in [old,via,alt]])
 allrows.extend(zip(old,via,alt,p,f,dl))
a=np.array(allrows)
print(len(a),np.quantile(abs(a[:,3]-a[:,4]),[.5,.99,1]),np.linalg.norm(a[:,:3],axis=0),np.sum(a[:,5]!=0))
