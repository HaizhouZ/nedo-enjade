from scene_test import *
for date in ['05','08']:
 w.network=net(date)
 w._fused_cache=None
 for k in frames:
  s=load(k);control=ctl(k)
  a=[rms(grad(s))]
  for j in range(200):
   r=w.iterate(s,control,compute_energy=False);w.accept(s,r)
   a.append(rms(grad(s)))
  print(date,k,[a[j] for j in [0,5,15,30,50,100,200]],flush=True)
  (root/f'net{date}-{k}.json').write_text(json.dumps(a))
