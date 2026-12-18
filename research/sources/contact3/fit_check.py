import torch as t,sys,numpy as np
from pathlib import Path
t.set_num_threads(1)
def weights(p):
 d=t.load(p,map_location='cpu',weights_only=True)['network']
 return t.cat([z.flatten().double() for z in d.values()])
w=weights('../official_fb/train/weights_500000.pt')
for p in sys.argv[1:]:
 x=weights(p);print(p,'relative change',float((x-w).norm()/w.norm()),'max',float((x-w).abs().max()))
