import pandas as pd,numpy as np
from pathlib import Path
root=Path(__file__).resolve().parent
x=pd.read_csv(root/'paired/trial.csv').query('801<=frame<=1000')
rows=[]
for key,mult in [('inertia_Nm',1),('rms_N',1000),('residual_Nm',1),('omega_change_rad_s',1),('load_N',1),('tangential_Nm',1)]:
 t=x.pivot(index=['frame','j'],columns='arm',values=key)*mult
 for gain in ['80','120']:
    full=t['L'+gain]-t.base
    direction=t['D'+gain]-t.base
    control=t['C'+gain]-t.base
    cross=full-direction-control
    for j in range(1,16):
        g=pd.DataFrame(dict(full=full,direction=direction,scale=control,interaction=cross,repeat=t.repeat-t.base)).xs(j,level='j')
        rows.append(dict(metric='rms_mN' if key=='rms_N' else key,gain=gain,j=j,**g.mean().to_dict(),direction_lower=(g.direction<0).sum(),full_lower=(g.full<0).sum(),scale_lower=(g.scale<0).sum(),floor=g.repeat.abs().median()))
d=pd.DataFrame(rows)
d.to_csv(root/'heads.csv',index=False)
print(d.query('gain=="120" and j==15').round(6).to_string(index=False))
