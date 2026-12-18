from pathlib import Path
src=Path(__file__).with_name('controls.py').read_text().split(' js=[]')[0]
src+="""
 import numpy as np
 keys=[k for k,p in net.named_parameters()]
 mask=torch.cat([torch.full((p.numel(),),k.startswith('scale_head'),dtype=torch.bool,device=dev) for k,p in net.named_parameters()])
 np.save(dest/'sensitivity_mask.npy',mask.cpu().numpy())
 for lab in ['F','C']:
  for t in [60000,70000,500000]:
   net.load_state_dict(snapshot(lab,t))
   js=[];norms=[];es=[];hs=[]
   for X in x:
    h,u=net.encode(X,A)
    z=net.scale_controller(h.mean(0))[2]
    m=u[:,2].norm().log()
    hs.append(h.detach().mean(0))
    es.append(torch.stack([z,m]).detach())
    def measure(q,retain):
     net.zero_grad(set_to_none=True)
     q.backward(retain_graph=retain)
     return torch.cat([p.grad.flatten() if p.grad is not None else torch.zeros_like(p).flatten() for p in ps])
    js.append(measure(z,True))
    norms.append(measure(m,False))
   J=torch.stack(js).double()
   N=torch.stack(norms).double()
   data={'z':torch.stack(es).cpu().numpy(),'h':torch.stack(hs).cpu().numpy()}
   for name,Y in [('scale',J),('amplitude',J+N),('direction',N),('head',J*mask),('trunk',J*(~mask))]:
    data['kernel_'+name]=(Y@Y.T).cpu().numpy()
    if lab=='F' and t==500000:data['effect_'+name]=(delta.double()@Y.T).cpu().numpy()
   np.savez(dest/f'sensitivity_{lab}{t}.npz',**data)
   print(lab,t,flush=True)
if __name__=='__main__':main()
"""
exec(compile(src,__file__,'exec'))
