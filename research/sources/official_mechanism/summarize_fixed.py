from pathlib import Path
import numpy as np
import csv
path=Path(__file__).parent
with (path/'matched.csv').open('w') as fp:
 w=csv.writer(fp)
 w.writerow('ver mode initial_max_rel u1_max_rel g15_med g15_p90 g15_paired_median_factor n_worse ratio_med'.split())
 for f in sorted(path.glob('fixed_*/matched.npz')):
    a=np.load(f)['metrics']
    v=f.parent.name[6:8]
    mode=f.parent.name[9:]
    b=np.load(path/('fixed_'+v+'_replay/matched.npz'))['metrics']
    assert np.isfinite(a).all() and a.shape==b.shape==(60,15,4)
    g=a[:,-1,0]
    vals=[*np.max(abs(a[:,0,:2]/b[:,0,:2]-1),0), np.median(g), np.quantile(g,.90),np.median(g/b[:,-1,0]),(g>b[:,-1,0]).sum(),np.median(g/a[:,0,0])]
    w.writerow([v,mode,*vals])
    print(v,mode,*['%.4g'%x for x in vals])
