from models import *
import numpy as np,pandas as pd,json
# Reuse previous 40+2 fits without editing any of the original tables.
exec((root.parent/'rules.py').read_text().replace("Path('../../template/columns')","root.parents[2]/'template/columns'").split('def get(')[0].replace("root.parents[2]/'template/columns'.read_text()","(root.parents[2]/'template/columns').read_text()"))
def panel(k,seeds,law='fb'):
 d=root/law if k in paths else root.parent
 a=np.stack([np.load(d/f'r{k}_{s}/{i:02}.npy') for s in seeds for i in range(27) if (s,i)!=(319,7)])
 assert np.allclose(a[:,:,0,0],1) and np.isfinite(a).all() and a.shape[1:]==(15,len(cols),len(cols))
 return a
def cal():
 co={}
 for k in paths:
  g=panel(k,train).mean((0,1))
  co[k]={name:fit(sub(g,v)).tolist() for name,v in templates.items()}
 (root/'weights.json').write_text(json.dumps(co,indent=2))
if __name__=='__main__':cal()
