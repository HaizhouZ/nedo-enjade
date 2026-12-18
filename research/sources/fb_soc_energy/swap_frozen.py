import csv
import numpy as np
from pathlib import Path

root = Path("segmented")
pcg = np.load(root/"pcg100.npy")
with (root/"frozen.csv").open("w") as f:
    out = csv.writer(f)
    out.writerow("frame outer needed torque sphere floor layers self swapped rms swapped_rms".split())
    for frame in range(805, 996, 10):
        soc, native = [np.load(f"dynamics/{name}/{frame}.npz") for name in ("soc","pcg")]
        np.testing.assert_array_equal(soc["start"], native["start"])
        for j in (10,15):
            s = soc[f"s{j}"].astype(float)
            t = native[f"s{j}"].astype(float)
            rot = np.stack([-s[:,1],s[:,0],s[:,2]*0],axis=1)
            change = (t[:,12:24]-s[:,12:24]).reshape(-1,4,3)
            force = s[:,3:6]
            swap = force + change.sum(1)
            diff = pcg[(frame-605)//10]-s[:,:3]
            needed = (diff*rot*soc["start"][:,6:7]*90000).sum()
            rms = lambda x: np.sqrt((x*x).sum()/len(x))
            out.writerow([frame,j,needed,(rot*force).sum(),*(rot[:,None]*change).sum((0,2)),(rot*swap).sum(),rms(force),rms(swap)])
a=np.genfromtxt(root/"frozen.csv",names=True,delimiter=",")
for j in (10,15):
    b=a[a["outer"]==j]
    print(j, {key:round(b[key].mean(),5) for key in b.dtype.names})
    print("match",[(b[key]*b['needed']>0).sum() for key in ('torque','swapped')])
