"""CPU counterfactual on the same FB500 trial, raw history and sphere tangential RHS."""
from block_split import *
from nedo.nn.network import LearnedOptimizer,MeshGraph,History
nets={}
step=int(sys.argv[1])
for key,root in [('baseline','../schur_unit/train500'),('contact','train500')]:
 net=LearnedOptimizer().eval()
 net.load_state_dict(t.load(Path(root)/f'weights_{step:06d}.pt',map_location='cpu',weights_only=True)['network'])
 nets[key]=net
@t.inference_mode()
def assess(arg):
 k,j=arg
 a=t.load(base/f'frame{k}-{j}.pt',map_location='cpu',weights_only=False)
 d=np.load(base/f'fb_{k:04d}_{j:02d}.npz')
 p=a['pre'];b=p['rhs'][0];n=len(b)
 assert np.array_equal(d['xyz'],p['trial'][:n].numpy())
 packet=p['packet'];ids=packet[:,:4].contiguous().view(t.int32).long();wt=packet[:,4:8].double()
 hi=t.where(wt!=0,ids,-1).amax(1)
 sel=(hi>=n)&(hi<n+2562)&((ids>=0)&(ids<n)&(wt!=0)).any(1)
 normal=unit(p['st'][sel,4:7].double());F=packet[sel,8:11].double()
 T=F-(F*normal).sum(1,keepdim=True)*normal
 ix=ids[sel];valid=(ix>=0)&(ix<n)
 f=t.zeros_like(b,dtype=t.float64).index_add_(0,ix[valid],(wt[sel,:,None]*T[:,None])[valid])
 K=packet[:,11:17].double()[:,[[0,1,2],[1,3,4],[2,4,5]]]
 valid=(ids>=0)&(ids<n)
 C=t.zeros((n,3,3),dtype=t.double).index_add_(0,ids[valid],(K[:,None]*wt.square()[...,None,None])[valid]).numpy()
 D=d['diag'].astype(float);bulk=D-C
 mat=C+bulk.trace(axis1=1,axis2=2)[:,None,None]*np.eye(3)/3
 assert mat.diagonal(axis1=1,axis2=2).min()>0
 P=t.from_numpy(np.linalg.inv(mat))
 def apply(g):return (P@g.double()[...,None]).squeeze(-1).float()
 e=a['edges'];graph=MeshGraph.build(t.cat([e,e.flip(0)],1),n)
 mask=t.zeros(n,dtype=t.bool)
 w=(np.cross([0.,0.,1.],d['xyz'])*d['mass'][:,None]).ravel()
 z=old[arg]
 out=dict(frame=k,outer=j,exact=float(z['exact']),work=float(z['work']),bj_rot=float(z['bj_rot']),bj_work=float(z['bj_work']))
 bj=np.linalg.solve(D,f.numpy().reshape(n,3,1)).ravel()
 assert np.isclose(w@bj,out['bj_rot'],rtol=1e-6,atol=1e-16)
 for key,net in nets.items():
  g,du,scale=a['hist']
  pc=key=='contact'
  hist=History(apply(g) if pc else g,du,scale)
  def predict(r):
   return net(gradient=-(apply(r) if pc else r)[None],history=hist,pinned=mask,graph=graph)[0][0].numpy().astype(float).ravel()
  u=predict(b)-predict(b-f.float())
  out[key+'_rot']=w@u;out[key+'_work']=f.numpy().ravel()@u
  if k%50==0:
   u=(predict(b+.01*f.float())-predict(b-.01*f.float()))/.02
   out[key+'_small_rot']=w@u;out[key+'_small_work']=f.numpy().ravel()@u
  else:out[key+'_small_rot']=out[key+'_small_work']=np.nan
 return out
if __name__=='__main__':
 path=f'response_{step:06d}.csv'
 with Pool(6) as pool,open(path,'w',buffering=1) as h:
  for i,z in enumerate(pool.imap(assess,old)):
   if not i:wr=csv.DictWriter(h,fieldnames=z);wr.writeheader()
   wr.writerow(z)
 x=np.genfromtxt(path,delimiter=',',names=True)
 assert len(x)==360
 for mode in ['','small_']:
  for j in [0,1,5,15]:
   r=x[np.isfinite(x['contact_'+mode+'rot']) & ((x['outer']==j) if j else True)]
   print(mode or 'full',j,len(r),'rot/exact%,work/exact%,rot/bj%,work/bj%')
   for key in ['baseline','contact']:
    v=r[key+'_'+mode+'rot'];u=r[key+'_'+mode+'work']
    slope=lambda q:100*(q@v)/(q@q)
    print(key,np.round([slope(r['exact']),100*np.median(u/r['work']),slope(r['bj_rot']),100*np.median(u/r['bj_work'])],4))
