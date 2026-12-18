from pathlib import Path
import sys
here=Path(__file__).resolve().parent
src=(here.parent/'cold.py').read_text()
src=src[:src.index(' def stats(k,j):')].replace("f'train/weights_{tag}.pt'","ckpt[tag]").replace('  rhs=state.rhs','  state.use_secant=False\n  rhs=state.rhs')
ckpt={m:here.parent.parent/d/'train/weights_500000.pt' for m,d in [('N','official_fb'),('M','minmap_native'),('C','cubic_al_embedded')]}
src+="""
 from enjade.common.fields import Field
 from nedo.nn.network import node_features
 from nedo.state import History
 I=view(o.integration.integers)[0]
 form=int(I[Field.contact_normal_form])
 print('form',form,I[Field.fb_inverse].view(torch.float32).item(),flush=True)
 assert abs(form)==(1 if tag=='M' else 2)
 nets=[]
 for key in ['N','M','C']:
  model=LearnedOptimizer().cuda().eval()
  model.load_state_dict(torch.load(ckpt[key],map_location='cpu',weights_only=True)['network'])
  nets.append(model)
 factor=torch.ones((),device='cuda')
 orig=net.forward
 def override(**kw):
  d,st=orig(**kw)
  return d*factor,st
 net.forward=override
 def residual():
  free.force_only()
  rows=view(h.rows)[0,:int(status[0,1])].long();rows=rows[rows>=0]
  pkt=view(o.assembly.contact_inputs)[0,rows]
  ids=pkt[:,:4].contiguous().view(torch.int32).long();wt=pkt[:,4:8].double()
  lam=view(h.state)[0,rows,:3].double()
  active=(ids>=0)&(ids<n)&(wt!=0)
  a=-free.r[:n].double()
  a.index_add_(0,ids[active],(wt[:,:,None]*lam[:,None])[active])
  return a.norm()/n**.5*1000
 def stiffness():
  rows=view(h.rows)[0,:int(status[0,1])].long();rows=rows[rows>=0]
  pkt=view(o.assembly.contact_inputs)[0,rows]
  normal=view(h.state)[0,rows,4:7].double()
  H=pkt[:,11:17][:,[0,1,2,1,3,4,2,4,5]].double().view(-1,3,3)
  kn=((H@normal[...,None]).squeeze(-1)*normal).sum(1)
  fn=(normal*pkt[:,8:11]).sum(1).clamp_min(0)
  act=kn>1e-4
  return torch.stack([act.sum(),kn[act].median(),kn[act].quantile(.9),kn.max(),kn.norm()/n**.5,(fn@kn)/fn.sum().clamp_min(1e-15)])
 def observe():
  f,_=node_features(gradient=-state.force(),history=state.hist,pinned=state.mask)
  obs=[state.hist.log_scale.flatten().exp()*1e6]
  for model in nets:
   latent,d=model.encode(f[0],state.graph)
   obs.extend([model.scale_controller(latent.mean(0)).exp(),d.square().mean(0).sqrt()])
  return torch.cat(obs)
 reset(605);step();step()
 graph=torch.cuda.CUDAGraph()
 with gpu._suspend_capture_gc(),torch.cuda.graph(graph,stream=torch.cuda.current_stream()):step()
 if len(sys.argv)<3:
  with open(here/f'detail_{tag}.csv','w',buffering=1) as fp:
   wr=csv.writer(fp);wr.writerow('frame j active Kmed K90 Kmax Kall Kload'.split()+[s+c for s in ['prev','N_gain','N_dir','M_gain','M_dir','C_gain','C_dir','scale','dx','actual'] for c in 'xyz']+['R','training_grad'])
   for i,k in enumerate(range(605,1201,10)):
    reset(k)
    np.testing.assert_allclose(trial[:n].cpu().numpy(),old['initial'][i],rtol=0,atol=2e-7)
    for j in range(1,16):
     before=trial[:n].clone()
     ob=observe();ks=stiffness()
     graph.replay()
     assert state.result[0].item() and not status[0,2].item() and not diag.any().item()
     d=state.hist.last_update[0]
     def mag(u):return u.square().mean(0).sqrt()*1e6
     vals=torch.cat([ks,ob,state.hist.log_scale.flatten().exp()*1e6,mag(d),mag(trial[:n]-before),residual()[None],(-rhs.double()*d).sum()[None]])
     wr.writerow([k,j,*vals.tolist()])
    if i%10==0:print(tag,k,flush=True)
 else:
  with open(here/f'pulse_{tag}.csv','w',buffering=1) as fp:
   wr=csv.writer(fp);wr.writerow('frame j factor R dx0 grad'.split())
   for i,k in enumerate(range(605,1201,10)):
    for j in [1,2,3,4,5,10,15]:
     for a in [1.,.8,1.2,1.00000001]:
      factor.fill_(1.)
      reset(k)
      for _ in range(j-1):graph.replay()
      assert not status[0,2].item()
      factor.fill_(a)
      graph.replay()
      assert state.result[0].item() and not status[0,2].item() and not diag.any().item()
      d=state.hist.last_update[0]
      wr.writerow([k,j,a,*torch.stack([residual(),d.norm()/n**.5*1e6,(-rhs.double()*d).sum()]).tolist()])
    if i%10==0:print('pulse',tag,k,flush=True)
"""+(here.parent/'cold.py').read_text().split('execNEVER')[0].split("   file.flush()")[-1]
exec(compile(src,__file__,'exec'))
