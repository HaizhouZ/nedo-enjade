from stable import *
from features import feature
import numpy as np
dest=Path(__file__).resolve().parent
for date in ['05','08','fb']:
 w.network=net(date if date!='fb' else '05')
 if date=='fb':w.network.load_state_dict(torch.load(dest/'../../../../../official_fb/train/weights_500000.pt',map_location=device,weights_only=True)['network'])
 w._fused_cache=None
 for k in frames:
  state=load(k)
  state.history=w.network.initial_history(state.positions[None])
  data=[]
  for it in range(50):
   x=state.candidate
   ins=w.network_inputs(state,x)
   r=-ins['gradient'][0]
   upd,hist=w.network_update(ins)
   A,H,G,ix,C=system(state)
   for idx,K in ((F,H),(B,G),(ix,C)):
    l=idx.shape[1]
    blocks=K.view(len(idx),l,3,l,3).diagonal(dim1=1,dim2=3).movedim(-1,1)
    A.index_add_(0,idx.flatten(),blocks.reshape(-1,3,3))
   j=r/A.diagonal(dim1=1,dim2=2)
   b=mul(torch.linalg.inv_ex(A)[0],r)
   out=w.evaluate_update(state,ctl(k),upd,hist,compute_energy=False)
   w.accept(state,out)
   data.append(torch.stack([r,upd[0],j,b,state.candidate-x]))
  data=torch.stack(data)
  Z,names=feature(data[:,:4].contiguous(),w.graph)
  assert torch.isfinite(Z).all()
  np.save(dest/f'cubic{date}_{k}.npy',Z.cpu().numpy())
  err=(data[:,1]-data[:,4]).flatten(1).norm(dim=1)/data[:,1].flatten(1).norm(dim=1)
  print(date,k,err.median().item(),err.max().item())
