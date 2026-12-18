from pathlib import Path
import numpy as np,pandas as pd,json
root=Path(__file__).resolve().parent
arms=json.loads((root/'matched/config.json').read_text())['arms']
df=pd.read_csv(root/'matched/trial.csv')
df=df[df.frame.isin(df.groupby('frame').size().loc[lambda t:t==len(arms)*15].index)]
assert not df.duplicated(['frame','arm','j']).any()
frames=sorted(df.frame.unique())
assert frames==list(range(605,605+len(frames)*10,10))
print(len(frames),'starts')
d=df.query('j==15').copy()
assert df.query('arm=="base"').valid.all()
assert (df.query('j==1 and arm=="base"').first_delta==0).all()
def table(frames,split):
    sub=d[d.frame.isin(frames)]
    ref=sub[sub.arm=='base'].set_index('frame').sort_index()
    result=[]
    for k,(g,l) in arms.items():
        x=sub[sub.arm==k].set_index('frame').sort_index()
        ok=x.valid.eq(1)&np.isfinite(x.force_N)&np.isfinite(x.net_N)
        ratio=(x.force_N/ref.force_N).where(ok,np.inf)
        net=(x.net_N/ref.net_N).where(ok,np.inf)
        f=x.force_N[ok]*1000
        score=np.sqrt(f.median()*f.quantile(.90)) if ok.all() else np.inf
        result.append(dict(split=split,arm=k,G=g,L=l,valid=ok.sum(),wins=(ratio<1).sum(),paired_pct=(ratio.median()-1)*100,median_mN=f.median(),P90_mN=f.quantile(.9),worst_mN=f.max(),net_pct=(net.median()-1)*100,first_pct=100*x.first_delta.median(),controller=x.first_ctrl_delta.median(),score=score))
    return pd.DataFrame(result).sort_values(['score','arm'])
if len(frames)<25:quit()
early=table(frames[:25],'cal')
picks=['base']
for mask in [early.G<early.L,early.G>early.L]:
 a=early[mask&early.G.gt(0)&early.L.gt(0)&np.isfinite(early.score)]
 if len(a):picks.append(a.arm.iloc[0])
sel=root/'selected.json'
if sel.exists():assert picks==json.loads(sel.read_text())
else:sel.write_text(json.dumps(picks))
print(picks)
print(early.round(3).to_string(index=False))
if len(frames)==50:
 late=table(frames[25:],'held')
 all50=table(frames,'all')
 print(late[late.arm.isin(picks+['repeat'])].round(3).to_string(index=False))
 print(all50.round(3).to_string(index=False))
 pd.concat([early,late,all50]).to_csv(root/'summary.csv',index=False)
