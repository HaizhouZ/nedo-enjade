import numpy as np
for name,p in [('pcg100','../contact3/rollout/PCG5x100_settled.npz'),('fblinear','linear500k/fblinearfast_settled.npz'),('fbclip','linear500k/fbclip_settled.npz'),('pcg8','rollout/PCG5x8_settled.npz')]:
 for path in [p,'radial_check/'+name+'_settled.npz']:
  d=np.load(path)
  z=d['metrics'][600:1200,-1,:2,8]
  print(name,'old' if path==p else 'new','mean sphere floor',*[z[l-601:h-600].mean(0).round(3) for l,h in [(601,800),(801,900),(901,1000),(1001,1050)]])
