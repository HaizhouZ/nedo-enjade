import os
from pathlib import Path
from sphere import clip,n
import numpy as np
from enjade import PlaneCfg
offset=int(os.environ['PLANE_OFFSET'])
dest=Path(__file__).parent/f'offset_{offset}um'
dest.mkdir(exist_ok=True)
end=n+2562
def setup(bodies):
 assert bodies.shape[1]==2948 and np.all(bodies[600:1201,2562:]==bodies[600,2562:])
 assert bodies[600,2562:,2].max()==0
 mesh,pinned,part=clip.fixed[-1];assert pinned
 keep=(mesh.faces<2562)
 assert np.all(keep.all(1)|(~keep).all(1))
 mesh.faces=mesh.faces[keep.all(1)].copy()
 mesh.vertices=mesh.vertices[:2562].copy()
 clip.rest=clip.rest[:end].copy()
 clip.pinned=clip.pinned[:end].copy()
 clip.labels=clip.labels[:end].copy()
 original=clip.scene
 def variant(**kw):
  cfg=original(**kw)
  assert not cfg.planes
  cfg.planes={'floor':PlaneCfg(offset=offset*1e-6)}
  return cfg
 clip.scene=variant
 return np.ascontiguousarray(bodies[:,:2562])
def check(o):
 import torch
 from enjade.common.fields import Field
 f=torch.from_dlpack(o.integration.scalars)[0]
 i=torch.from_dlpack(o.integration.integers)[0]
 t=torch.from_dlpack(o.plane.data.table).flatten()
 print('plane',t.tolist(),'cloth and prescribed half-thickness',f[int(i[Field.collision_thickness])].item(),f[int(i[Field.collision_thickness])+n].item())
 assert abs(float(t[8])-.6)<1e-6 and abs(float(t[3])-(.0005+offset*1e-6))<1e-8
