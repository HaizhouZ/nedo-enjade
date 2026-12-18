from pathlib import Path
exec(Path('check_long.py').read_text().split('for tag in sys.argv')[0])
import pandas as pd
for tag,pth in [('M','eval/long_pos_500000.npy'),('M50','scales/low/long_pos_s50.npy')]:
 y=pd.read_csv('hard/'+tag+'_long.csv')
 q=np.load(pth,mmap_mode='r')
 u=y[y[['xself','xlayers','xball']].sum(axis=1)>0]
 print(tag,len(u),u.frame.to_list())
 for j in u.frame:
  z=cross(np.vstack([q[j-600],b[j]]))
  assert z.sum()>0,(j,z)
 print(u.head(8).to_string(index=False))
 for w in [y[y.frame<=1200],y[y.frame>1200],y]:
  print(w.frame.min(),w.frame.max(),sum(w.over>1),sum(w.over>10),sum(w.physical>1),w.over.quantile([.5,.9,1]).values)
for tag in ('M','M50','F'):
 data=np.load('hard/'+tag+'.npz')['x']
 print('805 intersect',tag,cross(data[0,20]))
