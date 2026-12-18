from pathlib import Path
exec(Path(__file__).with_name('crossing.py').read_text().split('exec(compile')[0])
src=src[:src.index(' reset(605);step();step()')]+"""
 from nedo.nn.network import node_features
 other=LearnedOptimizer().cuda().eval()
 def loadmodel(m,name):
  m.load_state_dict(torch.load(f'../{name}/train/weights_500000.pt',map_location='cpu',weights_only=True)['network'])
 def physical(step):
  free.force_only()
  rows=view(h.rows)[0,:int(status[0,1])].long();rows=rows[rows>=0]
  pkt=view(o.assembly.contact_inputs)[0,rows]
  ids=pkt[:,:4].contiguous().view(torch.int32).long();wt=pkt[:,4:8].double()
  st=view(h.state)[0,rows].double()
  norm=st[:,4:7]
  f=pkt[:,8:11].double()
  active=(ids>=0)&(ids<n)&(wt!=0)
  dot=lambda a,b:(a*b).sum(-1)
  F=dot(norm,f)
  bulk=-free.r[:n].double()
  full=bulk.clone().index_add_(0,ids[active],(wt[:,:,None]*f[:,None])[active])
  assert (full-rhs).norm()/rhs.norm()<1.e-4
  base=dot(-bulk,step).sum()
  u=(step[ids.clamp(0,n-1)]*active[:,:,None]*wt[:,:,None]).sum(1)
  du=dot(u,norm)
  tn=dot(u,f-F[:,None]*norm)
  data=view(h.data)[0].T[rows].double()
  y=(trial[ids.clamp_min(0)].double()*wt[:,:,None]).sum(1)
  p=data[:,15]-dot(y,norm)
  ng=-F*du
  return torch.stack([base,ng.sum(),-tn.sum(),ng[p>.0001].sum(),ng[p<=.0001].sum(),ng.clamp_max(0).sum(),ng.clamp_min(0).sum(),p.max(),F.max()])
 reset(605);step();step()
 graph=torch.cuda.CUDAGraph()
 with gpu._suspend_capture_gc(),torch.cuda.graph(graph,stream=torch.cuda.current_stream()):step()
 law='F' if Path.cwd().name.endswith('control_fb') else 'C'
 for who in ['F','C']:
  models={'F':'cubic_al_control_fb','C':'cubic_al_embedded'}
  loadmodel(net,models[who]);loadmodel(other,models['C' if who=='F' else 'F'])
  with open(dest/f'signal_{law}{who}.csv','w',buffering=1) as f:
   wr=csv.writer(f);wr.writerow('frame j verify dot_target grad grad_z gain_z other_gain_z scale_z preR postR bulk normal tangent deep shallow neg pos depth maxload'.split())
   for k in range(605,1201,10):
    reset(k)
    for j in range(1,6):
     raw=-state.force()
     pre=state.hist.log_scale.clone()
     _,target=other(gradient=raw,history=state.hist,pinned=state.mask,graph=state.graph)
     def hook(module,inp,y):
      collected.append(y.detach())
      y.register_hook(lambda v:collected.append(v.detach()))
     collected=[]
     handle=net.scale_head.register_forward_hook(hook)
     with torch.enable_grad():state.step(True)
     handle.remove()
     assert state.result[0] and state.result[1] and len(collected)==2
     logit,back=collected
     delta=state.hist.last_update[0].double()
     step=state.hist.log_scale.clone()
     v=-state.force().double()*delta[None]
     grad=v.sum(1,keepdim=True)
     slopes=1-torch.tanh(logit.double()/2).square()
     pred=slopes*grad/grad.norm()
     err=(pred-back).norm()/back.norm().clamp_min(1.e-10)
     diff=(target.log_scale-step).double()
     vals=torch.stack([err,(grad*diff).sum(),grad.sum(),grad[0,0,2],(step-pre).exp()[0,0,2],(target.log_scale-pre).exp()[0,0,2],step.exp()[0,0,2]*1e6,raw.norm()/n**.5*1e3,state.force().norm()/n**.5*1e3])
     aux=physical(delta)
     assert abs(aux[:3].sum()-grad.sum())<1e-6*grad.abs().sum()+2e-8,(k,j,grad.sum(),aux[:3].sum())
     wr.writerow([k,j,*vals.tolist(),*aux.tolist()])
  print(law,who,flush=True)
"""+src[src.index('if __name__'):]
exec(compile(src,__file__,'exec'))
