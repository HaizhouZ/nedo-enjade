from param_probe import *
from nedo.train.runner import GraphedOptimizers
from triton_graph import SymmetricTritonGraph
def main():
 dev=torch.device('cuda')
 net=LearnedOptimizer().cuda().train()
 cfg=load_train_config(Path(os.environ['O'])/'train.yaml')
 ck=torch.load('train/checkpoint.pt',map_location=dev,weights_only=True)
 net.load_state_dict(ck['network'])
 opts=build_optimizers(net,cfg.train)
 for key,opt in opts.items():opt.load_state_dict(copy.deepcopy(ck['optimizers'][key]))
 opt=GraphedOptimizers(opts,net,dev,8)
 opt.set_lr(1.e-7)
 states=[(v,v.clone()) for o in opts.values() for s in o.state.values() for v in s.values() if torch.is_tensor(v)]
 print('optimizer',len(states),[g['lr'] for o in opts.values() for g in o.param_groups])
 ps=list(net.parameters())
 for p in ps:p.grad=torch.empty_like(p)
 gs=[p.grad for p in ps]
 theta0=torch.nn.utils.parameters_to_vector(ps).detach().clone()
 @torch.no_grad()
 def move(g):
  net.load_state_dict(ck['network'])
  for v,w in states:v.copy_(w)
  torch._foreach_copy_(gs,[a.view_as(p) for a,p in zip((g*8).split([p.numel() for p in ps]),ps)])
  opt.step(gs,8)
  return torch.nn.utils.parameters_to_vector(ps).detach().clone()
 probes=torch.load(dest/'control_grads.pt',map_location=dev,weights_only=True)
 for _ in range(4):move(probes[0][-1][0])
 assert torch.equal(move(probes[0][-1][0]),move(probes[0][-1][0]))
 thetas=[]
 for src,rep,j,err,(g,dz,da,d0) in probes:
  thetas.append(torch.stack([move(a) for a in (g,g+dz,g+da,g+d0,g*0)]))
 delta=torch.stack(thetas)-theta0
 print('delta',delta.norm(dim=2).mean(0),'intervention',(delta[:,1:]-delta[:,:1]).norm(dim=2).mean(0))
 x,labels,neighbors,ptr=torch.load(dest/'frozen.pt',map_location=dev,weights_only=True)
 n=x.size(1)
 net.load_state_dict(ck['network'])
 A=SymmetricTritonGraph(neighbors,ptr)
 js=[]
 for X in x:
  y,_=net.encode(X,A)
  z=net.scale_controller(y.mean(0))[2]
  net.zero_grad(set_to_none=True)
  z.backward()
  js.append(torch.cat([p.grad.flatten() if p.grad is not None else torch.zeros_like(p).flatten() for p in ps]))
 pred=delta.double()@torch.stack(js).double().T
 print('linear means',pred.mean((0,2)))
 class Graph64:
  def neighbor_mean(self,y):
   return torch.nn.functional.embedding_bag(neighbors,y,ptr,mode="mean",include_last_offset=True)
 gr=Graph64()
 net.double()
 @torch.no_grad()
 def readout(t):
  torch.nn.utils.vector_to_parameters(t.double(),net.parameters())
  outs=[]
  for b in x.split(20):
   inputs=b.double().transpose(0,1).contiguous()
   h=net.input_encoder(inputs)
   block=net.blocks[0]
   mean=gr.neighbor_mean(block.norm1(h).flatten(1)).reshape_as(h)
   h=h+block.projection(mean)
   h=h+block.mlp(block.norm2(h))
   outs.append(net.scale_controller(net.output_norm(h).mean(0))[:,2])
  return torch.cat(outs)
 ref=readout(theta0)
 print('readout error vs float32', (ref-labels[:,2]).abs().max())
 with open(dest/'controlled_effect.csv','w',buffering=1) as f:
  w=csv.writer(f);w.writerow('source batch j frame z0 fb swap_z swap_xyz no_scale momentum linear_fb linear_z linear_xyz linear_no_scale linear_momentum'.split())
  for idx,((src,rep,j,err,_),t) in enumerate(zip(probes,thetas)):
   if idx==0:momentum=readout(t[4])-ref
   assert torch.equal(t[4],thetas[0][4])
   eff=torch.stack([readout(p)-ref for p in t[:4]]+[momentum])
   if idx%10==0:print(idx,(eff-pred[idx]).abs().max().item())
   for i,v in enumerate(torch.cat([ref[None],eff,pred[idx]]).T.tolist()):
    w.writerow([src,rep,j,605+10*i,*v])
if __name__=='__main__':main()
