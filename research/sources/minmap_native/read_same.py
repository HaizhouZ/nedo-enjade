from pathlib import Path
import numpy as np,sys,torch
from nedo.nn.network import LearnedOptimizer,soft_clip
from triton_graph import SymmetricTritonGraph
root=Path('meaning/same')
@torch.no_grad()
def report(tag):
 path={'N':'../official_fb','F':'../cubic_al_control_fb','C':'../cubic_al_embedded','M':'.'}[tag[0]]
 net=LearnedOptimizer().cuda().eval()
 net.load_state_dict(torch.load(f'{path}/train/weights_{int(tag[1:])*1000:06d}.pt',map_location='cpu',weights_only=True)['network'])
 data,meta,nbr,ptr=torch.load(root.parent/'states_F500.pt',weights_only=True,map_location='cpu')
 g=SymmetricTritonGraph(nbr.cuda(),ptr.cuda())
 n=data.shape[1]
 idx=torch.arange(n,device='cuda')
 roll=(idx+2601)%n
 test=torch.randn(n,9,device='cuda')
 rd=(g.neighbor_mean(test[roll])-g.neighbor_mean(test)[roll]).abs().max().item()
 print(tag,'layer permutation error',rd,flush=True)
 perm=torch.randperm(n,generator=torch.Generator().manual_seed(317)).cuda()
 raw=data[1].cuda().clone()
 rand=torch.rand(n,generator=torch.Generator().manual_seed(317)).cuda()
 labels=[];modes=[]
 def run():
  now,old,move=raw.chunk(3,dim=1)
  values={};effects={}
  def mean(x):return x.mean()
  def rms(x):return mean(x.square()).clamp_min(1e-30).sqrt()
  def cos(a,b):return mean(a*b)/(rms(a)*rms(b))
  for name,u in [('g',now),('p',old),('d',move)]:
   norm=u.norm(dim=1)
   values[name+'_rms']=rms(u)
   values[name+'_z_rms']=rms(u[:,2])
   values[name+'_z_bias']=mean(u[:,2])/rms(u[:,2])
   values[name+'_z_abs']=mean(u[:,2].abs())
   values[name+'_mean']=mean(norm)
   values[name+'_l1l2']=mean(norm)/rms(norm)
   values[name+'_peak']=norm.amax()/rms(norm)
   values[name+'_neighbor']=cos(u,g.neighbor_mean(u))
   values[name+'_sat']=(u[:,2].abs()>.99).float().mean()
   values[name+'_active']=(norm>.1*rms(norm)).float().mean()
  for name,a,b in [('gp',now,old),('gd',now,move),('pd',old,move),('yd',now-old,move)]:
   values[name+'_cos']=cos(a,b)
   values[name+'_zcos']=cos(a[:,2],b[:,2])
   values[name+'_abs_corr']=cos(a.abs(),b.abs())
   values[name+'_loc']=mean((a*b).sum(1)/(a.norm(dim=1)*b.norm(dim=1)).clamp_min(1e-12))
   values[name+'_sign']=mean((a[:,2]*b[:,2]).sign())
  def infer(name,x):
   hidden,u=net.encode(soft_clip(x),g)
   m=hidden.mean(0)
   effects[name]=net.scale_controller(m)[2]
   return m
  m=infer('natural',raw)
  def arm(key,a,b,c):infer(key,torch.cat([a,b,c],1))
  for s in [.8,1.25,2.]:
   arm('current_'+str(s),now,old/s,move)
   arm('last_dx_'+str(s),now,old,move*s)
  arm('both_grad_10',now*10/10,old*10/10,move)
  arm('layer_all',now[roll],old[roll],move[roll])
  arm('layer_grad',now[roll],old,move)
  arm('layer_previous',now,old[roll],move)
  arm('layer_move',now,old,move[roll])
  arm('joint_permute',now[perm],old[perm],move[perm])
  arm('history_permute',now,old[perm],move[perm])
  arm('joint_invert',-now,-old,-move)
  arm('gradient_invert',-now,old,move)
  arm('move_invert',now,old,-move)
  if not labels:labels.extend(values);modes.extend(effects)
  return torch.cat([m,torch.stack(list(values.values())),torch.stack(list(effects.values()))])
 run();run()
 graph=torch.cuda.CUDAGraph()
 with torch.cuda.graph(graph,stream=torch.cuda.current_stream()):buf=run()
 y=torch.empty((len(data),len(buf)),device='cuda')
 data=data.cuda()
 for i in range(len(y)):
  raw.copy_(data[i]);graph.replay();y[i].copy_(buf)
 t=y.cpu().numpy()
 err=np.abs(t[:,96+len(labels)]-meta.numpy()[:,-1]).max()
 print(tag, 'max log-gain error',err,flush=True)
 if tag=='F500':assert err<.0001
 np.savez(root/f'probe_{tag}.npz',meta=meta.numpy(),latent=t[:,:96],features=t[:,96:96+len(labels)],pred=t[:,96+len(labels):],labels=labels,modes=modes)
if __name__=='__main__':
 torch.cuda.set_per_process_memory_fraction(.06)
 stream=torch.cuda.Stream()
 with torch.cuda.stream(stream):
  for tag in sys.argv[1:]:report(tag)
