from early import *
import torch.nn.functional as fn
def hhead(snapshot,h):
 sd=snapshot['net'];lin=lambda x,i:fn.linear(x,sd[f'scale_head.{i}.weight'],sd[f'scale_head.{i}.bias'])
 return lin(fn.silu(lin(h,0)),2)[:,2]
def gain(z):return (2*torch.tanh(z*.5)-1).exp()
def report(t,out):
 with open(here/out,'w') as f:
  w=csv.writer(f);w.writerow('step i FF FC CF CC trunk scale complete'.split())
  for i,(u,v) in t.items():
   defs=[hhead(b,a['fixed'][:,:96]) for a in [u,v] for b in [u,v]]
   for a,k in [(u,0),(v,3)]:assert torch.allclose(a['fixed'][:,-1],defs[k],atol=1e-4)
   result=torch.stack([gain(z) for z in defs],1)
   FF,FC,CF,CC=result.log().unbind(1)
   share=(CC-FC+CF-FF)/2
   scale=(CC-CF+FC-FF)/2
   for m,row in enumerate(torch.cat((result,torch.stack([share,scale,CC-FF],1)),1).tolist()):w.writerow([i,m,*row])
if __name__=='__main__':
 if sys.argv[1]=='orig':
  x,lab,neigh,ptr=torch.load(here.parent.parent/'frozen.pt',map_location='cuda',weights_only=True)
  g=SymmetricTritonGraph(neigh,ptr)
  net=LearnedOptimizer().cuda().eval()
  @torch.no_grad()
  def original(model,step):
   p='cubic_al_control_fb' if model=='F' else 'cubic_al_embedded'
   ck=torch.load(f'../{p}/train/weights_{step:06d}.pt',map_location='cpu',weights_only=True)['network']
   net.load_state_dict(ck)
   h=torch.stack([net.encode(v,g)[0].mean(0) for v in x])
   return {'net':ck,'fixed':torch.cat((h,net.scale_head(h)),1).cpu()}
  torch.set_num_threads(1)
  report({j:[original(m,j) for m in 'FC'] for j in range(10000,500001,10000)},'orig.csv')
 else:
  for prefix in sys.argv[1:]:
   a,b=[torch.load(here/f'{prefix}_{m}.pt',map_location='cpu',weights_only=True) for m in 'FC']
   report({i:(a[i],b[i]) for i in a},prefix+'_mix.csv')
