from pathlib import Path
import numpy as np,scipy.sparse as sp,torch as t,csv,sys
from multiprocessing import Pool
sys.path.insert(0,'../merit_unit')
from potential import response
base=Path('../rotation_merit');out=Path('secant')
def dot(x,y):return (x*y).sum(-1)
def unit(x):return x/x.norm(dim=-1,keepdim=True).clamp_min(1e-25)
norm=np.linalg.norm
def compare(z,tag,y,h,s):
 yn=norm(y);hn=norm(h)
 z[tag+'cos']=(y*h).sum()/max(yn*hn,1e-40)
 z[tag+'rel']=norm(y-h)/max(yn,1e-40)
 z[tag+'gain']=yn/max(hn,1e-40)
 z[tag+'sy']=(s*y).sum()
 z[tag+'sh']=(s*h).sum()
 good=(norm(s,axis=1)>0)&(norm(y,axis=1)>0)
 z[tag+'vpos']=np.mean(dot(s,y)[good]>0) if good.any() else np.nan
def metrics(z,s,y,h,ball,fy,fh):
 for tag,m in [('all',slice(None)),('ball',ball),('other',~ball)]:compare(z,tag,y[m],h[m],s[m])
 compare(z,'contact',fy,fh,s)
 z['nball']=ball.sum()
def contact(p,n,s):
 q=p['packet'];ids=q[:,:4].contiguous().view(t.int32).long();w=q[:,4:8].double()
 valid=(ids>=0)&(ids<n)&(w!=0);hi=t.where(w!=0,ids,-1).amax(1)
 mask=(hi>=n)&(hi<n+2562)&valid.any(1)
 K=q[:,11:17].double()[:,[[0,1,2],[1,3,4],[2,4,5]]]
 def scatter(f,which):
  m=valid&which[:,None]
  return t.zeros((n,3),dtype=t.double).index_add_(0,ids[m],(w[:,:,None]*f[:,None])[m]).numpy()
 d=(s[ids.clamp(0,n-1)]*(w*valid)[:,:,None]).sum(1)
 force=q[:,8:11].double()
 active=mask&((K.abs().sum((1,2))>0)|(force.abs().sum(1)>0))
 m=t.zeros(n,dtype=t.bool);m[ids[valid&active[:,None]]]=True
 return m.numpy(),scatter(force,mask),scatter((K@d[:,:,None]).squeeze(-1),mask),scatter,mask
def freeze(a):
 p=a['post'];old=a['pre'];q=p['packet'];st=p['st'].double();data=p['data'].double()
 i=q[:,:4].contiguous().view(t.int32).long().clamp_min(0)
 x=(p['trial'].double()[i]*q[:,4:8,None].double()).sum(1);slip=x-data[:,:3]
 N=st[:,4:7];axis=t.eye(3,dtype=t.double)[N.abs().argmin(1)]
 u=unit(t.linalg.cross(N,axis));v=t.linalg.cross(N,u)
 mu,eta,radius=data[:,[12,13,15]].T
 c=a['c'].double();cx,cy=a['ct'].double().T
 def evalf(L,T):
  fn,fu,fv,*_=response(dot(N,x)-radius,dot(u,slip),dot(v,slip),L,dot(T,u),dot(T,v),c,cx,cy,a['inv'].double(),a['width'].double(),mu,eta,dot(N,slip))
  return (N*fn[:,None]+u*fu[:,None]+v*fv[:,None])*st[:,7,None]
 saved=old['prior_st'].double();no=saved[:,4:7];z=saved[:,:3]
 live=(old['prior_keys']==p['keys']).all(1)&(dot(no,N)>.5)
 L=t.where(live,dot(z,no).relu(),0.)
 T=t.where(live[:,None],z-L[:,None]*no,0.)
 T=T-dot(T,N)[:,None]*N
 T=T*(mu*L/T.norm(dim=1).clamp_min(1e-25)).clamp_max(1.)[:,None]
 actual=evalf(dot(st[:,:3],N).relu(),st[:,:3])
 frozen=evalf(L,T)
 slots=t.zeros(65536,dtype=t.bool);slots[old['slots'].long()]=True
 return actual,frozen,live,live&slots[p['slots'].long()]
def run(arg):
 k,j=arg;z=dict(frame=k,outer=j)
 d=np.load(out/f'c{k}_{j}.npz')
 metrics(z,d['s'],d['y'],d['hv'],d['mask'],d['fy'],d['fh'])
 z['move']=norm(d['s']-d['raw'])/norm(d['raw'])
 cc=z;z=dict(frame=k,outer=j)
 a=t.load(base/f'frame{k}-{j}.pt',map_location='cpu',weights_only=False);d=np.load(base/f'fb_{k:04d}_{j:02d}.npz')
 p=a['pre'];r=a['post'];n=len(d['diag']);s=r['trial'][:n].double()-p['trial'][:n].double();v=s.numpy()
 y=(p['rhs'][0].double()-r['rhs'][0].double()).numpy()
 H=sp.bsr_matrix((d['blocks'].astype(float),d['col'],np.r_[0,np.bincount(d['row'],minlength=n).cumsum()]),shape=(n*3,n*3))
 hv=(H@v.ravel()).reshape(-1,3)+(d['diag']@v[:,:,None]).squeeze(-1)
 m0,f0,fh,_,_=contact(p,n,s);m1,f1,_,scatter,mask=contact(r,n,s)
 ball=m0|m1
 metrics(z,v,y,hv,ball,f0-f1,fh)
 z['move']=norm(v-d['fb'])/norm(d['fb'])
 actual,frozen,live,matched=freeze(a)
 native=r['packet'][:,8:11].double()
 z['err']=float((actual-native).norm()/native.norm());z['ballerr']=float((actual-native)[mask].norm()/native[mask].norm())
 z['newdual']=float((r['st'][~live,:3]).norm()/r['st'][:,:3].norm())
 for label,which in [('all',t.ones_like(mask)),('sphere',mask)]:
  delta=scatter(frozen-actual,which)
  common=scatter(frozen-actual,which&matched)
  for tag,m,yy,hh in ([('all',slice(None),y,hv),('ball',ball,y,hv)] if label=='all' else [('contact',slice(None),f0-f1,fh)]):
   z[tag+'unmatched']=norm(delta[m]-common[m])/norm(yy[m])
   z[tag+'matched']=norm(common[m])/norm(yy[m])
   compare(z,tag+'same',yy[m]-common[m],hh[m],v[m])
   z[tag+'dual']=norm(delta[m])/norm(yy[m])
   z[tag+'closure']=norm(yy[m]-delta[m]-hh[m])/norm(yy[m])
   compare(z,tag+'fixed',yy[m]-delta[m],hh[m],v[m])
 return cc,z
if __name__=='__main__':
 t.set_num_threads(1)
 if len(sys.argv)>1:
  for k,j in [(605,1),(800,5),(900,1),(1195,15)]:
   print(k,j,{a:round(b,5) for a,b in run((k,j))[1].items() if 'err' in a or 'cos' in a or 'dual' in a})
  quit()
 with Pool(6) as pool,open(out/'cubic.csv','w') as f,open(out/'fb.csv','w') as g:
  for i,(c,b) in enumerate(pool.imap(run,[(k,j) for k in range(605,1201,5) for j in (1,5,15)])):
   if not i:
    cw=csv.DictWriter(f,c.keys());bw=csv.DictWriter(g,b.keys());cw.writeheader();bw.writeheader()
   cw.writerow(c);bw.writerow(b)
