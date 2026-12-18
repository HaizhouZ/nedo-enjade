from recover import *
def split(p):
 rel,n,tan,u,mu=loc(p);q=p['pkt'].double();F=q[:,8:11];K=q[:,11:17][:,[[0,1,2],[1,3,4],[2,4,5]]]
 d=rel(p['dx']);z=F-(K@d[:,:,None]).squeeze(-1);v=norm(u+tan(d))*300
 R=dot(z,n).relu()*mu;R0=dot(p['st'][:,:3].double(),n).relu()*mu;raw=norm(tan(z));f=norm(tan(F))
 w=v*R;deficit=(R-raw).relu()*v
 gap=deficit.sum().clamp_min(1e-30)
 # Split the gap interval [raw,R] at the incoming radius.
 hi=(R-t.maximum(raw,R0)).relu()*v;lo=deficit-hi
 def ratio(a):return float(a.sum()/w.sum().clamp_min(1e-30))
 return dict(cap=float(w.sum()),lack=float(gap),growth=float(hi.sum()/gap),growinggap=float(deficit[R>1.05*R0].sum()/gap),shrink=ratio((R<R0*.95)*w),flat=ratio(((R>=R0*.95)&(R<=R0*1.05))*w),grow=ratio((R>R0*1.05)*w),sat=ratio((raw>=.98*R)*w),zero=ratio((R0<1e-8)*w),oldcap=ratio(t.minimum(R0,R)*v),Fonly=ratio(t.minimum(f,R)*v),actual=ratio(t.minimum(raw,R)*v),actual_load=float(R.sum()/.6),pre_load=float(R0.sum()/.6),churn=float((R-R0).abs().sum()/(R+R0).sum().clamp_min(1e-20)),demandF=float(((R-f).relu()*v).sum()),demandK=float(((R-raw).relu()*v).sum()),defold=float((deficit[(R>1.05*R0)&(R0>1e-8)]).sum()/gap))
rows=[]
for file in sorted(base.glob('*.pt')):
 frame,method=file.stem.split('_');_,data=t.load(file,map_location='cpu',weights_only=True)
 for j,p in enumerate(data[:-1],1):rows.append(dict(frame=int(frame),method=method,j=j,**split(p)))
with open(base/'split.csv','w') as f:
 w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
keys='churn grow flat sat oldcap Fonly actual growth growinggap defold'.split()
for m in ('pcg','native','literal'):
 print(m,*keys)
 for r in rows:
  if r['method']==m and r['frame']==905 and r['j'] in (2,3,5,8,10,12,14,15):
   print(r['j'],*['%.3f'%r[k] for k in keys])
 for k0 in (10,15):
  a=[r for r in rows if r['method']==m and r['j']>=k0]
  print('med>=',k0,*['%.3f'%np.median([r[k] for r in a]) for k in keys])
