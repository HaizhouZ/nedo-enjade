import predict
from reduced import *
t.set_grad_enabled(False)
for folder in ('cubic_05','cubic_08','cubic_w96d1','hard_hard_w96d1'):
 p=here/folder
 for tag in ('tp96-88-368-90-96','ttp96-88-368-90-96'):
  w=predict.load(p/(tag+'.pt'))
  nb,ptr=t.load(p/'edges.pt',map_location='cuda',weights_only=True)
  r,d,s,l,m,u=sample(p,[615])
  new=lambda x:t.cat([t.zeros_like(x[:,:1]),x[:,:-1]],1).squeeze(0)
  x=(r[0],new(r),new(s),l[0])
  a,b=predict.predict(w,nb,ptr,*x)
  y,z=Reduced(w)(prepare(*x),graph(p,15))
  c=(l[0]+z).clamp_min(-20.)
  e=float((a-y*c.exp()).norm()/a.norm())
  print(folder,tag,e,float((b-c).abs().max()),sum(k.numel() for k in w.values()))
  assert e<1.e-4
