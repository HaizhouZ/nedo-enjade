from pathlib import Path
import numpy as np, torch, sys
from nedo.nn.network import LearnedOptimizer,soft_clip
from triton_graph import SymmetricTritonGraph
root=Path('meaning');out=root/'heads'
torch.set_num_threads(3)
torch.cuda.set_per_process_memory_fraction(.1)
@torch.no_grad()
def test(tag):
 data,meta,nbr,ptr=torch.load(root/f'states_{tag}.pt',map_location='cpu',weights_only=True)
 data=data.cuda()
 path={'M':'.','N':'../official_fb','C':'../cubic_al_embedded','F':'../cubic_al_control_fb'}[tag[0]]
 net=LearnedOptimizer().cuda().eval()
 net.load_state_dict(torch.load(path+'/train/weights_500000.pt',weights_only=True,map_location='cpu')['network'])
 graph=SymmetricTritonGraph(nbr.cuda(),ptr.cuda())
 n=data.size(1);assert n==13005
 roll=(torch.arange(n,device='cuda')+2601)%n
 b=net.blocks[0]
 raw=data[1].clone();ix=torch.arange(128,device='cuda')
 ids=torch.randint(n,(900,128),device='cuda',generator=torch.Generator(device='cuda').manual_seed(888))
 labels=[]
 def evaluate():
  x=soft_clip(raw)
  h0=net.input_encoder(x)
  nb=b.projection(graph.neighbor_mean(b.norm1(h0)))
  def fuse(e,l):
   v=e+l
   return net.output_norm(v+b.mlp(b.norm2(v)))
  def decode(h):
   return net.direction_head(h).tanh()
  h=fuse(h0,nb)
  mid=net.direction_head[:2](h)
  u=net.direction_head[2](mid).tanh()
  ctrl=net.scale_controller(h.mean(0))
  vals={}
  def add(name,v):
   ang=(u*v).sum()/(v.norm()*u.norm()).clamp_min(1e-24)
   vals[name]=torch.stack([(u-v).norm()/u.norm(),ang,v.norm()/u.norm(),(v-u).norm()/((u[roll]-u).norm().clamp_min(1e-15))])
  add('neighbors',decode(fuse(h0,nb[roll])))
  add('center',decode(fuse(h0[roll],nb)))
  add('both',decode(fuse(h0[roll],nb[roll])))
  add('mean_only',decode(h.mean(0,keepdim=True)).expand_as(u))
  add('action_mean',u.mean(0,keepdim=True).expand_as(u))
  for key,idx in [('current',[0]),('prev_g',[1]),('prev_u',[2]),('history',[1,2])]:
   inp=torch.cat([a[roll] if i in idx else a for i,a in enumerate(x.chunk(3,1))],1)
   v=net.input_encoder(inp)
   add(key,decode(fuse(v,b.projection(graph.neighbor_mean(b.norm1(v))))))
  un=graph.neighbor_mean(x)
  g,p,v=x.chunk(3,1)
  def dot(a,b):return (a*b).sum(1,keepdim=True)
  signals=torch.cat([g,p,v,*un.chunk(3,1),dot(g,v),dot(g,p),dot(v,p),u],1)
  if not labels:labels.extend(vals)
  test=torch.cat([signals[ix],h[ix],mid[ix]],1)
  return test,torch.stack(list(vals.values())),ctrl,(u[roll]-decode(fuse(h0[roll],nb[roll]))).abs().amax(),u
 evaluate();evaluate()
 capture=torch.cuda.CUDAGraph()
 with torch.cuda.graph(capture,stream=torch.cuda.current_stream()):y,r,c,err,uu=evaluate()
 Y=torch.empty((900,*y.shape),device='cuda');R=torch.empty((900,*r.shape),device='cuda');C=torch.empty(900,3,device='cuda');E=torch.empty(900,device='cuda');U=torch.empty((900,n,3),device='cuda')
 for j in range(900):
  raw.copy_(data[j]);ix.copy_(ids[j]);capture.replay()
  Y[j].copy_(y);R[j].copy_(r);C[j].copy_(c);E[j].copy_(err);U[j].copy_(uu)
 e1=(C-meta[:,4:].cuda()).abs().amax().item()
 e2=(U.reshape(60,15,n,3)[:,:-1]-data.view(60,15,n,9)[:,1:,:,6:]).abs().amax().item()
 print(tag,e1,e2,E.max().item(),flush=True)
 assert e1<1e-4 and e2<1e-4 and E.max()<1e-4
 np.savez(out/f'{tag}.npz',sample=Y.cpu().numpy(),effects=R.cpu().numpy(),labels=labels,meta=meta.numpy())
if __name__=='__main__':
 with torch.cuda.stream(torch.cuda.Stream()):
  for name in sys.argv[1:]:test(name)
