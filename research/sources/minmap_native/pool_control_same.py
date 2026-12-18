"""Change the measure on the existing hidden states only. Matching by joint magnitude bins."""
import sys,numpy as np,torch
from pathlib import Path
from nedo.nn.network import LearnedOptimizer,soft_clip
from triton_graph import SymmetricTritonGraph
root=Path('meaning')
@torch.no_grad()
def run(tag):
 path={'N':'../official_fb','F':'../cubic_al_control_fb','C':'../cubic_al_embedded','M':'.'}[tag[0]]
 net=LearnedOptimizer().cuda().eval()
 net.load_state_dict(torch.load(f'{path}/train/weights_{int(tag[1:])*1000:06d}.pt',map_location='cpu',weights_only=True)['network'])
 data,meta,nbr,ptr=torch.load(root/'states_F500.pt',weights_only=True,map_location='cpu')
 graph=SymmetricTritonGraph(nbr.cuda(),ptr.cuda())
 data=data.cuda()
 meta=meta.cuda()
 N=data.size(1)
 rows=[]
 for j in range(len(data)):
  if j%15==0:continue
  x=data[j]
  h,_=net.encode(soft_clip(x),graph)
  g,p,u=x.chunk(3,dim=1); d=u*meta[j,1:4].exp()
  def rank(a):return a.argsort().argsort()*5//N
  def tweak(feature,bin):
   pos=(feature>0).float();neg=(feature<0).float()
   def count(v):
    return torch.zeros(250,device=v.device).scatter_add_(0,bin,v)[bin]
   ca,cb=count(pos),count(neg)
   # Difference of two measures. Each arm transfers up to half the mass of the minority group per bin.
   w=torch.minimum(ca,cb)*(pos/ca.clamp_min(1)-neg/cb.clamp_min(1))
   return w
  bins=rank(g.norm(dim=-1))*25+rank(d.norm(dim=-1))*5+rank(p.norm(dim=-1))
  axes=rank(g[:,2].abs())*25+rank(d[:,2].abs())*5+rank(p[:,2].abs())
  gd=(g*d).sum(1);gp=(g*p).sum(1)
  W=torch.stack([tweak(gd,bins+125*(gp>0).long()),tweak(g[:,2]*d[:,2],axes+125*(gp>0).long()),tweak(gp,bins+125*(gd>0).long())])
  W=W*(.10/(.5*W.abs().mean(1,keepdim=True)).clamp_min(.10))
  m=h.mean(0)
  change=(W@h)*(.5/N)
  out=net.scale_controller(torch.cat([m[None],m+change,m-change]))[:,2]
  rows.append(torch.cat([out[:1]-net.scale_controller(h.mean(0))[2],out[1:4]-out[4:],W.abs().mean(1)*.5]))
 a=torch.stack(rows).cpu().numpy()
 assert np.abs(a[:,0]).max()<1e-4
 np.savetxt(root/f'same_controlled_{tag}.csv',a,delimiter=',',header='error,gd,gd_vertical,gp,mass_gd,mass_gd_vertical,mass_gp',comments='')
 for i,name in enumerate(['g.dx','gz.dxz','g.prev']):
  mask=a[:,i+4]>.0999;y=a[mask,i+1];mass=a[mask,i+4]
  print(tag,name,len(y),sum(y<0),np.percentile(100*np.expm1(y),[10,90]).round(2),np.round(100*np.median(np.expm1(y)),3),np.round(100*np.median(mass),2))
if __name__=='__main__':
 torch.cuda.set_per_process_memory_fraction(.05)
 for tag in sys.argv[1:]:run(tag)
