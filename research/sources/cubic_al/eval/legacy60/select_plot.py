from choose import *
L=[]
for f in range(605,1201,10):
 idx,a=get(f)
 for key,(g,v,k,p) in zip(idx,a.transpose(1,0,2)):
  if -75<g[0]<-14 and g[0]<g.min()+12 and v.max()<1800 and g.max()>4 and k[0]<20 and k[-1]>45 and v[-1]>v[0]:
   xx=g/abs(g.min());yy=v/v.max()
   D=np.hypot(xx[:,None]-xx,yy[:,None]-yy)+np.eye(11)*100
   score=D.min()+.35*np.partition(D,1,axis=0)[1].mean()-.015*np.hypot(np.diff(xx),np.diff(yy)).sum()
   L.append((score,f,key,g,v,k))
for s,f,key,g,v,k in sorted(L,reverse=True)[:5]:print(f,key,g.round(1),v.round(),k.round(1))
