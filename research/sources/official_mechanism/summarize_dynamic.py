from pathlib import Path
import numpy as np
import csv
path=Path(__file__).parent
with (path/"summary.csv").open("w") as fp:
 w=csv.writer(fp)
 w.writerow("checkpoint mode angle g1_med g15_med ratio_med ratio_p90 g15_p90 norm_u1_med norm_u15_med scale15_med".split())
 for f in sorted(path.glob("??_*/metrics.npz")):
    d=np.load(f)
    a=d["metrics"]
    assert a.shape==(600,15,4) and np.isfinite(a).all()
    g=a[:,:,0]
    r=g[:,-1]/g[:,0]
    m=np.median
    vals=[d["phi"][-1].mean(),m(g[:,0]),m(g[:,-1]),m(r),np.quantile(r,.9),np.quantile(g[:,-1],.9),m(a[:,0,1]),m(a[:,-1,1]),m(a[:,-1,2])]
    w.writerow([f.parent.name[:2],f.parent.name[3:],*vals])
    print(f.parent.name,*["%.4g"%v for v in vals])
