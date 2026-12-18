from pathlib import Path
exec(Path(__file__).with_name('causal.py').read_text().rsplit('exec(compile',1)[0])
src=src[:src.index(' flags=torch.')] + """
 from nedo.nn.network import node_features
 other=LearnedOptimizer().cuda().eval()
 other.load_state_dict(torch.load('../cubic_al_embedded/train/weights_500000.pt',map_location='cpu',weights_only=True)['network'])
 net.load_state_dict(torch.load('../cubic_al_control_fb/train/weights_500000.pt',map_location='cpu',weights_only=True)['network'])
 actual=torch.empty((1,n,3),device='cuda')
 flags=torch.zeros(4,dtype=torch.bool,device='cuda')
 def hybrid(*,gradient,history,pinned,graph):
  features,raw=node_features(gradient=gradient,history=history,pinned=pinned)
  pairs=[]
  for model in [net,other]:
   hidden,dr=model.encode(features.flatten(0,1),graph)
   ctrl=model.scale_controller(hidden.reshape(1,n,-1).mean(dim=1,keepdim=True))
   pairs.append((dr.reshape(1,n,3),ctrl))
  direction,controller=[torch.where(flags[0] if i==0 else flags[1:],pairs[1][i],pairs[0][i]) for i in (0,1)]
  scale=(history.log_scale+controller.to(history.log_scale.dtype)).clamp_min(-20.)
  dx=scale.exp()*direction
  actual.copy_(dx)
  return dx, History(raw,dx,scale)
 net.forward=hybrid
"""+src[src.index(' def read():'):src.index(' arms=')]+"""
 with open(dest/f'live_{law}.csv','w',buffering=1) as f:
  wr=csv.writer(f);wr.writerow('law direction scale frame j R rhs error g gL bulk normal deep nDeep Lmax pmax sz maxDz top1 ok status diag'.split())
  for direction in ['F','C']:
   for code in ['self','all','early','z','zearly','xy','repeat']:
    who=(direction=='C')
    switches=[]
    for j in range(16):
     change=code not in ('self','repeat') and (not code.endswith('early') or j<=5)
     xy=who^(change and not code.startswith('z'))
     zz=who^(change and code!='xy')
     switches.append([who,xy,xy,zz])
    masks=torch.tensor(switches,device='cuda',dtype=torch.bool)
    for k in range(605,1201,10):
     reset(k)
     for j in range(1,16):
      flags.copy_(masks[j]);graph.replay()
      if j in [3,5,10,15]:
       row=read().tolist()
       wr.writerow([law,direction,code,k,j,*row])
       if row[-3:]!=[1.,0.,0.]:break
    print(law,direction,code,flush=True)
"""+src[src.index('if __name__'):]
exec(compile(src,__file__,'exec'))
