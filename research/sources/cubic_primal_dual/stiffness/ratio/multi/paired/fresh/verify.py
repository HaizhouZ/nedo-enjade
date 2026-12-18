from pathlib import Path
exec(Path(__file__).with_name('spinfit.py').read_text().split('for key in sys.argv[2:]')[0])
import json,csv
assert active
weights=json.loads((dest/'sphere_weights.json').read_text())
law=sys.argv[1]
def algstep(name,key,r,prev,step,state):
 if name=='net':return w.network_update(w.network_inputs(state,state.candidate))
 coef=weights[f'active_{law}_{key}_{name}']
 if name=='mix':
  a,b,c1,d,e,f,g=coef
  z=r.square().mean().sqrt().clamp_min(1.e-18)
  h=prev.square().mean().sqrt()
  y=r/(norm(r)+z)*z
  a0=w.graph.neighbor_mean(y)
  delta=(a*r/z if step==0 else 0.)+(b*h/z+f)*y+(c1*h/z+g)*a0+d*prev+e*w.graph.neighbor_mean(prev)
  return delta[None],state.history
 if name=='adaptiveGraph':
  a,b,c1,d,e=coef
  z=r.square().mean().sqrt().clamp_min(1.e-18)
  h=prev.square().mean().sqrt()
  y=r/(norm(r)+z)*h
  delta=(a*r/z if step==0 else b*y+c1*w.graph.neighbor_mean(y)+d*prev+e*w.graph.neighbor_mean(prev))
 else:
  A,H,G,ix,C=system(state)
  for idx,K in ((F,H),(B,G),(ix,C)):
   l=idx.shape[1]
   blocks=K.view(len(idx),l,3,l,3).diagonal(dim1=1,dim2=3).movedim(-1,1)
   A.index_add_(0,idx.flatten(),blocks.reshape(-1,3,3))
  delta=coef[0]*r/A.diagonal(dim1=1,dim2=2)
  if name=='JacobiHB':delta+=coef[1]*prev
 return delta[None],state.history
def replay(key,k,alg):
 hit.zero_()
 x=q[k-2].clone();v=(q[k-2]-q[k-3])*300
 s=audit.setup(x,v,audit.u(k))
 initx=init[frames.index(k)].clone()
 r=-audit.at(s,initx.clone())
 s.history=w.network.initial_history(s.positions[None])
 prev=torch.zeros_like(r);pos=[];res=[]
 for j in range(15):
  upd,hist=algstep(alg,key,r,prev,j,s)
  prev=upd[0]
  w.accept(s,w.evaluate_update(s,audit.u(k),upd,hist,compute_energy=False))
  r=-grad(s)
  res.append(r.double().norm()/len(r)**.5*1000)
  pos.append((s.candidate-initx).double())
 return torch.stack(pos),torch.stack(res)
hit=torch.zeros(1,device=device,dtype=torch.long)
single=os.getenv('RULE','')
with (dest/f'{law}{single}_paths.csv').open('w')as f:
 wr=csv.writer(f);wr.writerow('weight frame rule step rnet rfit diff net'.split())
 for key in sys.argv[2:]:
  w.network=loadnet(key,LearnedOptimizer,device);w._fused_cache=None;w.iteration_graph=None
  for k in frames[1::2]:
   ref,r0=replay(key,k,'net')
   for alg in ([single] if single else ['Jacobi','JacobiHB','adaptiveGraph']):
    pos,res=replay(key,k,alg)
    M=torch.stack([r0,res,(pos-ref).flatten(1).norm(dim=1),ref.flatten(1).norm(dim=1)],1).cpu().numpy()
    assert np.isfinite(M).all()
    for j,row in enumerate(M):wr.writerow([key,k,alg,j+1,*row])
   f.flush()
   if k%100==15:print('done',key,k)
