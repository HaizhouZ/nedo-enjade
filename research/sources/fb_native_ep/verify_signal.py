import fb,sys
from endpoint import *
sys.path.insert(0,'../merit_unit')
from potential import response
torch.set_num_threads(1)
def dot2(a,b):return (a*b).sum(-1)
for frame in (605,905,1195):
 for outer in (1,5,15):
  d=torch.load(f'../fb_olddual/actual/{frame}-{outer}.pt',map_location='cpu',weights_only=True)
  p=d['pre'];dx=d[300]['dx'];X=p['X']
  D=torch.zeros_like(X);D[:len(dx)]=dx
  packet=p['pkt'];cap=len(packet)
  status=torch.tensor([0,cap],dtype=torch.int32);rows=torch.arange(cap,dtype=torch.int32)
  I=torch.tensor([d['inv'],d['width']]).float().view(torch.int32)
  args=[status,rows,rows,p['st'],p['data'].T.contiguous(),p['c'],p['ct'],packet]
  ids=packet[:,:4].contiguous().view(torch.int32).long();a=packet[:,4:8].double()
  data=p['data'].double();st=p['st'].double();n=st[:,4:7]
  t=torch.nn.functional.normalize(torch.linalg.cross(n,torch.eye(3,dtype=torch.double)[n.abs().argmin(1)]),dim=1)
  b=torch.linalg.cross(n,t);h=st[:,:3];L=dot2(n,h).relu()
  y=((X.double()+D.double())[ids.clamp_min(0)]*a[:,:,None]).sum(1)
  slip=y-data[:,:3];mu=data[:,12]
  fn,u,v,*_=response(dot2(y,n)-data[:,15],dot2(t,slip),dot2(b,slip),L,dot2(h,t),dot2(h,b),p['c'].double(),*p['ct'].double().T,d['inv']+0*L,d['width']+0*L,mu,data[:,13],dot2(slip,n))
  errs=[]
  for post,proj in [(False,False),(False,True),(True,False)]:
   G=torch.zeros_like(X)
   buf=G.cuda();endpoint_mesh[(1,)](I.cuda(),X.cuda(),D.cuda(),*[a.cuda() for a in args],buf,post,proj,cap,len(X),0,1);G=buf.cpu()
   ft=t*u[:,None]+b*v[:,None]
   if proj:ft*=((mu*L)/ft.norm(dim=1).clamp_min(1e-30)).clamp_max(1)[:,None]
   F=packet[:,8:11].double() if post else -st[:,7:8]*(ft+n*(fn.relu() if proj else fn)[:,None])*(p['c']>0)[:,None]
   ref=torch.zeros_like(X,dtype=torch.double)
   for j in range(4):
    m=(ids[:,j]>=0)&(ids[:,j]<len(X))
    ref.index_add_(0,ids[m,j],F[m]*a[m,j,None])
   errs.append(float((ref-G).norm()/ref.norm()))
  print(frame,outer,errs,flush=True)
  assert max(errs)<.001
