from law import *
import sys
def report(label):
 s,x,y,j,base,end,sv,A,B=setup(label)
 idx=((x[:,2]>0)|(x[:,3]>0)|(y[:,3]>0))&(x[:,4]>0)
 x=x[idx];y=y[idx];s=s[idx];m=len(j)
 def reduce(z):
  return np.stack([np.bincount(s,-z*u,minlength=m) for u in x[:,10:].T],1)
 def nrm(g):return g[:,2]/np.maximum(np.linalg.norm(g,axis=1),1.e-30)
 L=x[:,3];M=y[:,3];p=x[:,2];r=x[:,4]*x[:,5];w=x[:,6]
 ff=F(x,L);cf=C(x,L);fc=F(x,M);cc=C(x,M)
 gain=y[:,7]/x[:,7];den=x[:,7]
 print('active',len(x),'weight diff',(gain!=1).sum(),'neg',(ff<0).sum(),'max neg',ff.min())
 print('errors',np.linalg.norm(reduce(ff)-A),np.linalg.norm(reduce(cc*gain)-B))
 true=base+B-A
 queries={'FB':base,'Cpost_Fhist':base+reduce(cf-ff),'Fpost_Chist':base+reduce(fc-ff),'FB_Cweight':base+reduce((gain-1)*ff),'Cpost_Chist':base+reduce(cc-ff),'C_normal':true,'C_full':end,'FB_pos':base+reduce((-ff).clip(0)),'FB_no_width':base+reduce(F(x,L,'hard')-ff),'FB_zeroold':base+reduce(F(x,L*0)-ff),'C_zeroold':base+reduce(C(x,L*0)-ff),'Cpost_Fhist_Cweight':base+reduce(gain*cf-ff),'Fpost_Chist_Cweight':base+reduce(gain*fc-ff)}
 split={'negative':ff<0,'entry':(L==0)&(p>0),'nonposDepth':p<=0,'pOutside':p>w,'pInside':(p>0)&(p<=w),'release':(L>0)&(p<np.minimum(w,r*L)),'compress':(L>0)&(p>=np.minimum(w,r*L)),'floor':x[:,0]<0}
 for k,mask in split.items():
  queries[k]=base+reduce(np.where(mask,cf-ff,0))
  queries['exc_'+k]=base+reduce(np.where(~mask,cf-ff,0))
 results=[]
 for key,v in queries.items():
  flip=v[:,2]*base[:,2]<0; tflip=true[:,2]*base[:,2]<0
  better=(base[:,2]>0)&(v[:,2]<0);worse=(base[:,2]<0)&(v[:,2]>0)
  results.append([key,flip.sum(),better.sum(),worse.sum(),(v[:,2]>0).mean(),nrm(v).mean(),(nrm(v)-nrm(base)).mean(),(flip&tflip).sum(),(flip&~tflip).sum()])
 tab=pd.DataFrame(results,columns=['arm','flip','bigger','smaller','shrink','g','delta','tp','fp']).set_index('arm')
 tab.to_csv(d/f'cases_{label}.csv')
 out=pd.DataFrame({'j':j})
 for k,v in queries.items():out[k]=nrm(v)
 out.to_csv(d/f'sample_{label}.csv',index=False)
 print(tab.round(4).to_string())
 print('err flips',[(q,(np.sign((base+reduce(f)-A)[:,2])!=np.sign(qv[:,2])).sum()) for q,qv,f in [('F',base,ff),('C',true,cc*gain)]])
if __name__=='__main__':report(sys.argv[1])
