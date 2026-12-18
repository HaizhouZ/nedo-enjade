from pathlib import Path
exec(Path(__file__).with_name('crossing.py').read_text().split('exec(compile')[0])
src=src[:src.index(' for weight in [')]+"""
 from nedo.nn.network import node_features
 from nedo.state import History
 law='F' if Path.cwd().name.endswith('_fb') else 'C'
 weights={}
 for label,path in [('F','cubic_al_control_fb'),('C','cubic_al_embedded')]:
  for st in range(10000,500001,10000):
   weights[label,st]=torch.load(f'../{path}/train/weights_{st:06d}.pt',map_location='cuda',weights_only=True)['network']
 obs=LearnedOptimizer().cuda().eval()
 with open(dest/'history'/f'fixed_{law}.csv','w',buffering=1) as f:
  wr=csv.writer(f);wr.writerow('law frame j model step gainX gainY gainZ sx sy sz rawX rawY rawZ'.split())
  for i,k in enumerate(range(605,1201,10)):
   reset(k)
   for j in range(1,5):
    if j>1:
     a=-state.force()
     feature,_=node_features(gradient=a,history=state.hist,pinned=state.mask)
     hidden=feature.flatten(0,1);h=state.hist.log_scale.flatten().clone()
     rows=[]
     for (label,st),ck in weights.items():
      obs.load_state_dict(ck)
      y,_=obs.encode(hidden,state.graph)
      z=obs.scale_head(y.mean(0))
      ctrl=2.0*torch.tanh(z/2.0)-1
      rows.append(torch.cat([ctrl.exp(),(h+ctrl).exp()*1e6,z]))
     for (label,st),row in zip(weights,torch.stack(rows).tolist()):wr.writerow([law,k,j,label,st,*row])
    graph.replay()
    assert state.result[0].item() and not status[0,2].item() and not diag.any().item()
   if i%10==0:print('fixed',k,flush=True)
 with open(dest/'history'/f'own_{law}.csv','w',buffering=1) as f:
  wr=csv.writer(f);wr.writerow('law frame j step sx sy sz rawX rawY rawZ backX backY backZ R'.split())
  for st in [10000,20000,50000,100000,150000,200000,250000,300000,350000,400000,450000,500000]:
   net.load_state_dict(weights[law,st])
   for i,k in enumerate(range(605,1201,10)):
    reset(k)
    for j in range(1,6):
     before=state.hist.log_scale.flatten().clone()
     graph.replay()
     if not state.result[0].item() or status[0,2].item() or diag.any().item():break
     sc=state.hist.log_scale.flatten().clone()
     grad=-(state.force()[0].double()*state.hist.last_update[0].double()).sum(0)
     deriv=1-((sc-before+1)*.5).square()
     b=grad/grad.norm().clamp_min(1.e-24)*deriv
     wr.writerow([law,k,j,st,*torch.cat([sc.exp()*1e6,grad,b]).tolist(),float(rhs.double().norm()/n**.5*1000)])
   print('own',st,flush=True)
"""+src[src.index('if __name__'):]
exec(compile(src,__file__,'exec'))
