import sys,numpy as np,pandas as pd
from pathlib import Path
here=Path(__file__).resolve().parent
sys.path.insert(0,str(here.parent))
from law import F,C,get
tables=[]
for label in ['FFF','CCC']:
 g,s,x,j=get(label,'F')
 # Post-trial stencils and multipliers held fixed throughout each comparison
 ix=(x[:,4]>0)&(x[:,12]!=0)
 s=s[ix];x=x[ix]
 def reduce(z):return np.bincount(s,-x[:,12]*z,minlength=len(g))
 p=x[:,2];L=x[:,3];w=x[:,6]
 p0=p+x[:,10:13].sum(1)
 pz=p+x[:,12]
 def val(u):
  old=x[:,2].copy();x[:,2]=u
  f=F(x,L);c=C(x,L)
  x[:,2]=old
  return f,c
 f,c=val(p)
 f0,c0=val(p0)
 fz,cz=val(pz)
 true=g[:,3,2];n=len(g)
 post=true+reduce(c-f)
 delta=reduce(c-f)
 base=reduce(c0-f0)
 fromZ=reduce(cz-fz)
 tbl=dict(traj=[label]*n,j=j,F=true,C=post,old=base,change=delta-base,atZ=fromZ,vert=delta-fromZ)
 for k,mask in [('entry',(p0<=0)&(L==0)&(p>0)),('entryZ',(pz<=0)&(L==0)&(p>0)),('zeroL',(L==0)&(p>0)),('inside',(p>0)&(p<=w)),('silent',(f0==0)&(c0==0)),('active',(L>0)&(p>0)),('neg',p<=0)]:
  tbl[k]=reduce((c-f)*mask)
  tbl[k+'F']=reduce(f*mask)
  tbl[k+'C']=reduce(c*mask)
  if k=='entry':
   m=mask&(p<=w)&(x[:,8]==0)
   print(label,mask.sum(),m.sum(),np.median(p[m]*1e6),np.median(f[m]/c[m]),np.max(abs(f0[mask])),np.max(abs(c0[mask])),(x[mask,8]>0).sum())
 tables.append(pd.DataFrame(tbl))
t=pd.concat(tables,ignore_index=True)
t.to_csv(here/'paired.csv',index=False)
def compare(a,b):
 return [int(((a>0)&(b<0)).sum()), int(((a<0)&(b>0)).sum()),int((a>0).sum()-(b>0).sum())]
q=[]
for u in [t,t[t.traj=='FFF'],t[t.traj=='CCC']]:
 a,b=u.F,u.C
 for k in 'old change atZ vert entry entryZ zeroL inside silent active neg'.split():
  q.append([len(u),u.traj.iloc[0],k,*compare(a,a+u[k]),*compare(a,b-u[k]),*compare(a,b)])
 for k in ['entry','silent','zeroL']:
  print(len(u),k,'remove F vs C',compare(a,a-u[k+'F']),compare(b,b-u[k+'C']))
r=pd.DataFrame(q,columns='n source effect shrink_to_grow grow_to_shrink net restA restB restNet fullA fullB fullNet'.split())
print(r.head(11).to_string(index=False));r.to_csv(here/'effects.csv',index=False)
