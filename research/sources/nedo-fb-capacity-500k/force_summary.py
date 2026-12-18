from pathlib import Path
import pandas as pd
import sys
root=Path(sys.argv[1]);t=pd.read_csv(root/'trial.csv')
assert not t.duplicated(['arm','j','frame']).any()
assert t.groupby('frame').size().nunique()==1
t['rms_mN']=t.rms_N*1e3
out=[]
for tag,q in [('full',t),('fast',t[t.frame.between(801,1000)])]:
 for j in [1,5,15]:
    g=q[q.j==j]
    b=g[g.arm.str.startswith('w96d1')].set_index('frame')
    for name,d in g.groupby('arm'):
        r=d.set_index('frame')
        assert b.index.equals(r.index)
        pair=b.valid.eq(1)&r.valid.eq(1)
        r=r[pair];ref=b[pair]
        out.append(dict(phase=tag,j=j,arm=name,n=len(b),valid=d.valid.sum(),paired=len(r),median_mN=r.rms_mN.median(),p90_mN=r.rms_mN.quantile(.9),median_net_N=r.net_N.median(),median_load_N=r.load_N.median(),wins=sum(r.rms_mN<ref.rms_mN),change_pct=100*((r.rms_mN/ref.rms_mN).median()-1)))
df=pd.DataFrame(out)
df.to_csv(root/'report.csv',index=False)
print(df[df.j==15].round(3).to_string(index=False))
