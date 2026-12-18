from recover import *
def info(p,which):
 rel,n,tan,u,mu=loc(p);q=p['pkt'].double();F=q[:,8:11];K=q[:,11:17][:,[[0,1,2],[1,3,4],[2,4,5]]]
 d=rel(p[which]);z=F-(K@d[:,:,None]).squeeze(-1);v=norm(u+tan(d))*300
 old=p['st'][:,:3].double()
 R=dot(z,n).relu()*mu;R0=dot(old,n).relu()*mu;raw=norm(tan(z));f=norm(tan(F));T=norm(tan(p['rec'].double())) if which=='dx' else t.minimum(raw,R)
 return t.stack([R0,R,norm(tan(old)),f,raw,T,v,norm(u)*300,norm(tan(d))*1e6],1).numpy()
rows=[]
for file in sorted(base.glob('*.pt')):
 frame,method=file.stem.split('_');fr,data=t.load(file,map_location='cpu',weights_only=True)
 for j,p in enumerate(data[:-1],1):
  arr=info(p,'dx');alt=info(p,'alt') if method!='pcg' else arr
  nex=data[j];_,_,tang,_,_=loc(nex); nf=norm(tang(nex['pkt'][:,8:11].double()))
  bykey=dict(zip(map(tuple,nex['keys'].tolist()),nf.tolist()))
  for key,x,y in zip(p['keys'].tolist(),arr,alt):
   rows.append((frame,method,j,*key,*x,*y[1:2],*y[4:7],bykey.get(tuple(key),np.nan)))
names='frame method j id1 id2 R0 R T0 F raw outT speed speed0 du altR altraw altT altv nextF'.split()
with open(base/'growth.csv','w') as f:
 w=csv.writer(f);w.writerow(names);w.writerows(rows)
a=np.rec.fromrecords(rows,names=names)
for method in ['pcg','native','literal']:
 m=a[a.method==method]
 for k in [.05,.25,1.]:
  for l,h in [(1,15),(10,15)]:
   z=m[(m.R0>1.e-6)&(m.R>m.R0*(1+k))&(m.speed>.01)&(m.j>=l)&(m.j<=h)]
   def r(v):return (v.sum()/(z.R-z.R0).sum()).round(4)
   print(method,k,l,len(z),'growth,sum ratios: old->F F->raw raw->rec total, sat cnt',round((z.R-z.R0).sum(),3),r(z.F-z.T0),r(z.raw-z.F),r(z.outT-z.raw),r(z.outT-z.T0),round(np.mean(z.outT>=.98*z.R),4),'use',round(z.outT.sum()/z.R.sum(),4))
   if k==.05 and l==1:
    b=z[np.isfinite(z.nextF)&(z.j<15)]
    print('matched',len(b),'F rec nextF / R',*[round(v.sum()/b.R.sum(),4) for v in [b.F,b.outT,b.nextF]])
    if method=='native':
     print('same rows use orig,only alt tangent,only alt normal,alt both',*[round(v.sum()/u.sum(),4) for v,u in [(z.outT,z.R),(np.minimum(z.altraw,z.R),z.R),(np.minimum(z.raw,z.altR),z.altR),(z.altT,z.altR)]])
     print('old point',z[(z.frame=='905')&(z.id1==14827)&(z.id2==64640)&(z.j==15)])
 if method=='pcg':
  z=m[(m.frame=='905')&(m.id1==14827)&(m.id2==64640)]
  print('key',np.round(np.stack([z.j,z.R0,z.R,z.T0,z.F,z.raw,z.outT,z.speed,z.nextF],1),6))
  z=m[(m.frame=='905')&(m.R0>.01)&(m.R>m.R0*1.5)&(m.speed>.01)&(m.j<15)&np.isfinite(m.nextF)]
  for row in sorted(z,key=lambda r:r.R-r.R0,reverse=True)[:3]:print(row)
