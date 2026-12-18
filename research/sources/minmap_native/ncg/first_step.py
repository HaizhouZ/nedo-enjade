"""In unpreconditioned PR+ p1=r1, so the old projection is directly observable."""
import pandas as pd,numpy as np
from pathlib import Path
here=Path(__file__).resolve().parent
def step(t,j):
 return pd.read_csv(here/f'{t}.csv').query('j==@j').set_index('frame').sort_index()
a=step('pr',1);b=step('pr',2);c=step('sd',2)
assert len(a)==len(b)==len(c)==60 and (b.beta>0).all()
assert np.allclose(a.alpha*a.pHp,a.pTr)
ratio=b.rz/a.rz
projection=ratio-b.beta
assert np.allclose((b.pTr-b.rz)/b.beta/a.rz,projection,rtol=1e-4,atol=1e-5)
df=pd.DataFrame(dict(beta2=b.beta,rhs_ratio=np.sqrt(ratio),old_vs_fresh=b.beta/np.sqrt(ratio),
                     projected_ratio=projection,cosine=projection/np.sqrt(ratio),
                     first_pr=a.mN,first_sd=step('sd',1).mN,R2_pr=b.mN,R2_sd=c.mN))
df.to_csv(here/'first_step.csv')
print(df.median().round(5));print('PR worse',int((b.mN>c.mN).sum()),'max first discrepancy mN',(df.first_sd-df.first_pr).abs().max())
