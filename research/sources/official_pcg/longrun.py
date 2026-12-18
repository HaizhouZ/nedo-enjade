from scene_test import *
for date in ['05','08']:
 w.network=net(date);w._fused_cache=None
 for k in frames:
  s=load(k);control=ctl(k)
  a=[grad(s).square().mean().sqrt()]
  for j in range(1000):
   r=w.iterate(s,control,compute_energy=False);w.accept(s,r)
   a.append(grad(s).square().mean().sqrt())
   if j+1 in [200,1000]:torch.save(s.candidate.clone(),root/f'end-{date}-{k}-{j+1}.pt')
  a=torch.stack(a).tolist()
  print(date,k,[np.median(a[j-49:j+1]) for j in [200,500,800,1000]],flush=True)
  (root/f'long{date}-{k}.json').write_text(json.dumps(a))
