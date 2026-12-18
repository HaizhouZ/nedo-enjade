from mix import *
import itertools
@torch.no_grad()
def run():
 x,lab,neigh,ptr=torch.load(here.parent.parent/'frozen.pt',map_location='cuda',weights_only=True)
 g=SymmetricTritonGraph(neigh,ptr)
 net=LearnedOptimizer().cuda().eval()
 def load(law,step):
  folder='control_fb' if law=='F' else 'embedded'
  return torch.load(f'../cubic_al_{folder}/train/weights_{step:06d}.pt',map_location='cuda',weights_only=True)['network']
 def h(v):
  y=net.input_encoder(v)
  block=net.blocks[0]
  w=block.norm1(y).transpose(0,1).contiguous()
  m=g.neighbor_mean(w.flatten(1)).reshape(w.shape).transpose(0,1)
  y=y+block.projection(m)
  y=y+block.mlp(block.norm2(y))
  return net.output_norm(y).mean(1)
 def read(v):
  return torch.cat([h(t) for t in v.split(6)])
 def ctrl(u):
  return net.scale_controller(u)[:,2]
 stepchange=[];yi=[]
 for law in 'FC':
  prev=None
  for step in range(10000,500001,10000):
   ck=load(law,step)
   net.load_state_dict(ck)
   u=read(x)
   if prev:
    net.load_state_dict(prev[0])
    a,b=ctrl(prev[1]),ctrl(u)
    net.load_state_dict(ck)
    c,d=ctrl(prev[1]),ctrl(u)
    tr=((b-a)+(d-c))*.5;hd=d-a-tr
    stepchange.append([law,step,*torch.stack([a.mean(),d.mean(),tr.mean(),hd.mean(),(d-a).mean()]).tolist()])
   prev=ck,u
   if step in [10000,50000,60000,70000,80000,100000,200000,300000,400000,500000]:
    for mask in itertools.product([0,1],repeat=3):
     v=x*x.new_tensor(mask).repeat_interleave(3)
     y=ctrl(read(v))
     yi.append([law,step,''.join(map(str,mask)),y.mean().item(),y.exp().median().item()])
 with open(here/'within.csv','w') as f:
  w=csv.writer(f);w.writerow('law step pre post trunk head total'.split());w.writerows(stepchange)
 with open(here/'input.csv','w') as f:
  w=csv.writer(f);w.writerow('law step features avglog gain'.split());w.writerows(yi)
run()
