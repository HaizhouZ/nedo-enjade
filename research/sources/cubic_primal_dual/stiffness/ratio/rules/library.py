import torch
def rms(u,axis=(1,2)):
 return u.square().mean(axis,keepdim=True).clamp_min(1e-32).sqrt()
def length(u):return u.square().sum(-1,keepdim=True).clamp_min(1e-32).sqrt()
def inputs(r,p,s,P):
 g=rms(r)
 x=r/g;y=p/g;z=s/rms(s)
 # operators on the current RHS, previous RHS and previous proposal
 out={'one':torch.ones_like(r),'r':x,'p':y,'s':z}
 for name,a in [('r',x),('p',y),('s',z)]:
  out[name+'A']=a/rms(a,1)
  for level,b in [('L',.15),('M',.6),('H',2.5),('V',9.)]:
   out[name+level]=a/(length(a)+b)
   out[name+'t'+level]=torch.tanh(a/b)
  for suf in ['', 'L','M','H','tM','tH']:
   out['P'+name+suf]=P(out[name+suf])
  neigh=out['P'+name]
  for lvl,b in [('L',.15),('H',1.5)]:
   out[name+'patch'+lvl]=a/(length(a)+length(neigh)+b)
   out[name+'smooth'+lvl]=neigh/(length(a)+length(neigh)+b)
 for code,b in [('L',.15),('M',.6),('H',2.5)]:
  for name,u in [('r',x),('p',y),('s',z)]:
   out[name+'joint'+code]=u/(length(x)+length(y)+length(z)+b)
 for name,u,v in [('rs',x,z),('sr',z,x),('pr',y,x),('rp',x,y),('ps',y,z),('sp',z,y),('rn',x,out['Pr']),('nr',out['Pr'],x),('sn',z,out['Ps'])]:
  a=u/(length(u)+.3);b=v/(length(v)+.3)
  out[name+'dot']=b*(a*b).sum(2,keepdim=True)
  out[name+'gate']=a/(1+length(v))
  out[name+'axis']=torch.tanh(u)*torch.tanh(v).square()
  out[name+'delta']=(u-v)/(length(u-v)+.5)
 return out
def info(r,p,s):
 return torch.cat([rms(r,1).log(),rms(r).log().expand(-1,-1,3), (r.abs().mean(1,keepdim=True)/rms(r,1)), ((r*p).mean(1,keepdim=True)/rms(r,1)/rms(p,1)), ((r*s).mean(1,keepdim=True)/rms(r,1)/rms(s,1))],dim=1)
