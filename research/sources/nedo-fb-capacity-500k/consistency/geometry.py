from complement import *
def norm(x):return np.linalg.norm(x,axis=1)
def align(x,n,n2):
 a=np.cross(n,n2)
 z=np.cross(a,x)
 return x+z+np.cross(a,z)/(1+dot(n,n2))[:,None]
def study(k,j):
 tag='w128d1' if k==741 else 'w96d1'
 prefix=f'../soc_audit/{tag}/{k}-{j}-'
 a,d0=read('pre',prefix);b,d=read('step',prefix)
 D=np.zeros_like(a['x']);D[:len(d['d'])]=d['d']
 mask=b['same'];old=np.searchsorted(a['keys'],b['keys'][mask])
 def subset(a,index):return {k:v[index] if k not in ['q','x','w'] else v for k,v in a.items()}
 pre={**subset(a,old),'x':b['x'],'l':b['l'][mask]};post=subset(b,mask)
 assert np.array_equal(pre['keys'],post['keys'])
 assert np.array_equal(pre['p'][:,:4].copy().view('i4'),post['p'][:,:4].copy().view('i4'))
 n,m=[t['n']/norm(t['n'])[:,None] for t in [pre,post]]
 l=post['l']
 delta=np.arccos(np.clip(dot(n,m),-1,1))*180/np.pi
 def violation(nl,y=l):
  L=dot(nl,y)
  return norm(y-nl*L[:,None])-post['mu']*L
 def total(**kw):return merit(**{**post,**kw}).sum()
 # Incoming multiplier is held fixed for the matched set. Newly created contacts have no history.
 prior=np.zeros_like(b['l']);prior[mask]=a['l'][old]
 restored,_,_=recover({**b,'l':prior},0.)
 rotated=b['l'].copy()
 rotated[mask]=align(l,n,m)
 matched_only=b['l'].copy();matched_only[mask]=restored[mask]
 tf=np.zeros_like(d['rhs'],dtype=float)
 ids=b['p'][:,:4].copy().view('i4')
 def forces(load):
  f=np.zeros_like(tf)
  for i in range(4):
   idx=ids[:,i]; ok=(idx>=0)&(idx<len(tf))
   np.add.at(f,idx[ok],b['p'][ok,4+i,None]*load[ok])
  return d['bulk']+f
 restored_R=forces(restored)
 rms=lambda z:np.linalg.norm(z)/np.sqrt(len(tf))
 error=rms(forces(b['l'])-d['rhs'])
 M=merit(**b)
 result=dict(frame=k,j=j,rms_check=error,rms_rotated=rms(forces(rotated)),rms_matched=rms(forces(matched_only)),n=len(l),loaded=int((norm(l)>1e-4).sum()),angle_p95=np.percentile(delta,95),angle_max=max(delta),violated_pre=int((violation(n)>1e-4).sum()),violated_post=int((violation(m)>1e-4).sum()),violation_max=violation(m).max(),merit_violated=M[mask][violation(m)>1.e-4].sum(),cached_gap=merit(**pre).sum(),same=total(),new=M[~mask].sum(),old_n_only=total(n=pre['n']),old_weights_ref=total(p=pre['p'],ref=pre['ref']),old_compliance=total(c=pre['c']),rotated=total(l=align(l,n,m)),restored_same=total(l=restored[mask]),restored_all=merit(**{**b,'l':restored}).sum(),rms_before=np.linalg.norm(d['rhs'])/np.sqrt(len(tf)),rms_restored=np.linalg.norm(restored_R)/np.sqrt(len(tf)))
 return result
if __name__=='__main__':
 v=pd.DataFrame([study(k,j) for k in (760,761,762) for j in range(1,5)]+[study(741,6)])
 v.to_csv('geometry.csv',index=False)
 print(v[v.j.isin([2,6])].T.round(6).to_string())
