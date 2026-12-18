from law import *
import sys
def run(label):
 s,x,y,j,base,end,sv,A,B=setup(label)
 idx=((x[:,2]>0)|(x[:,3]>0)|(y[:,3]>0))&(x[:,4]>0)
 x=x[idx];y=y[idx];s=s[idx];m=len(j)
 def red(z):
  return np.bincount(s,-z*x[:,12],minlength=m)
 L=x[:,3];M=y[:,3];p=x[:,2];c=x[:,4];u=x[:,5];r=c*u;w=x[:,6]
 ff=F(x,L);cf=C(x,L);fc=F(x,M);cc=C(x,M)
 e=x[:,7];gain=y[:,7]/e
 dz=x[:,12]
 f=base[:,2]
 a=5e5
 groups={
 'unloaded':(L==0)&(p>0)&(p<=w),
 'relax_inside':(L>0)&(p>0)&(p<np.minimum(r*L,w)),
 'add_inside':(L>0)&(p>0)&(p>=np.minimum(r*L,w))&(p<=w),
 'beyond':p>w,
 'outside':p<=0}
 assert np.all(np.stack(list(groups.values())).sum(0)==1)
 z=groups['unloaded'];print('closed', abs(ff[z]-2*p[z]*e[z]/((1+7*u[z])*c[z])).max())
 for k,t in groups.items():
  print('group',k,t.sum(),np.mean(ff[t]>cf[t]),'depth',np.median(p[t])*1e6,'F',np.median(ff[t]/e[t]),'C',np.median(cf[t]/e[t]),'dz neg fraction',np.mean(dz[t]<0))
  if k=='unloaded':
   print('pstar',np.median(2/((1+7*u[t])*c[t]*a))*1e6,'median ratio',np.median(ff[t]/cf[t]))
 print('L=0, p>0 total',np.sum((L==0)&(p>0)),'L>0,p<=0',np.sum((L>0)&(p<=0)))
 direct=f+red(cf-ff)
 z=groups['relax_inside']
 print('opposite recovery in soft',np.mean(ff[z]<e[z]*L[z]),np.mean(cf[z]>e[z]*L[z]))
 print('dpos rela',np.mean((cf[z]>ff[z])&(dz[z]>0)))
 res=[]
 def report(kind,v,target):
  A=(v<0)&(f>0);B=(v>0)&(f<0)
  res.append([kind,A.sum(),B.sum(),A.sum()-B.sum(),np.sum((f*v<0)&(target*f<0)),np.sum((v*target<0)&(target*f<0))])
 for k,t in list(groups.items())+[('all',p==p),('soft', (p>0)&(p<=w)),('unloaded_relax',groups['unloaded']|groups['relax_inside']),('lowerForceDuringCompression',(ff>cf)&(dz<0)),('higherForceDuringSeparation',(ff<cf)&(dz>0))]:
  branch=red((cf-ff)*t)
  report(k,f+branch,direct);report('exc_'+k,direct-branch,direct)
  if k in groups:
   for q,mask in [('opening',dz>0),('closing',dz<0)]:
    report(k+'_'+q,f+red((cf-ff)*t*mask),direct)
 tab=pd.DataFrame(res,columns=['name','up','down','net','tp','missed'])
 tab.to_csv(d/f'group_{label}.csv',index=False)
 obs=pd.DataFrame(dict(arm=label,j=j,FB=f,law=direct,hist=f+red(fc-ff),law_hist=f+red(cc-ff),hist_w=f+red(fc*gain-ff),law_w=f+red(cf*gain-ff),both=f+B[:,2]-A[:,2],C=end[:,2]))
 for k,t in groups.items():obs[k]=red((cf-ff)*t)
 obs.to_csv(d/f'raw_{label}.csv',index=False)
if __name__=='__main__':run(sys.argv[1])
