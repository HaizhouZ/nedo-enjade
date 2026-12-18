import pandas as pd,numpy as np,sys
a=pd.read_csv(sys.argv[1]);assert len(a)==720 and np.isfinite(a.select_dtypes('number')).all().all()
k=['action','mode']
a['tail']=a.frame.isin([745,805,825,845,855,1075,1095,1195])
a['rel']=100*a['drop']/a.pcg_drop
a['over']=a.R15>100
b=a.groupby(k)[['rel','ax','ay','az','dxum','R3','R15','rhs15']].median()
b['P90']=a.groupby(k).R15.quantile(.9)
b['over']=a.groupby(k).over.sum()
b['tail8']=a[a['tail']].groupby(k).R15.median()
b['load8']=a[a['tail']].groupby(k).load15.median()
print(b.round(3).to_string())
print('r15 paired lower than native',a.assign(less=a.R15<a.frame.map(a.query('action=="base"').set_index('frame').R15)).groupby(k).less.sum().to_dict())
b.to_csv(sys.argv[1]+'.summary.csv')
