import numpy as np,csv
r=list(csv.DictReader(open('linear6000/ablation.csv')))
for col in ['force_rms_N','hard_sq','hard_max']:
 a=np.array([float(x[col]) for x in r]).reshape(2,60,16)
 for j in [2,5,10,15]:
  x,y=a[:,:,j];print(col,j,'median',np.median(x),np.median(y),'wins',sum(y<x),'p95',np.quantile(x,.95),np.quantile(y,.95),'max',x.max(),y.max(),'nonzero',sum(x>0),sum(y>0),'total',x.sum(),y.sum())
