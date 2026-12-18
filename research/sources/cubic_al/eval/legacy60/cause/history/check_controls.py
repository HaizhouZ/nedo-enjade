from param_probe import *
net=LearnedOptimizer()
data=torch.load(dest/'control_grads.pt',map_location='cpu',weights_only=True)
names=[k for k,p in net.named_parameters()]
pieces=torch.stack([r[-1] for r in data]).split([p.numel() for p in net.parameters()],dim=-1)
for name,part in zip(names,pieces):
 if name.startswith('direction_head'):
  assert not part[:,1:].any()
 if name.startswith('scale_head'):
  assert (part[:,0]+part[:,3]).abs().max()<1e-5
  print(name,'zero-ablation error',float((part[:,0]+part[:,3]).abs().max()))
 if name.startswith('scale_head.2'):
  assert not part[:,1,:part.size(-1)//3*2].any()
print('direction gradients unchanged in',len(data),'paired interventions')
