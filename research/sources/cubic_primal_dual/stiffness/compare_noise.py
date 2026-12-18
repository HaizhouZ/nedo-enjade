import pandas as pd
frames={}
for name in ['fb','cubic','sphere','cloth']:
 a=pd.read_csv(name+'_noise.csv')
 assert len(a)==90 and a['shift'].max()<1e-6
 frames[name]=a.groupby('frame').median()['ratio']
q=pd.DataFrame(frames)
q.to_csv('late_sensitivity.csv')
print(q.quantile([.1,.5,.9]))
print(q.lt(q.fb,axis=0).sum())
print(pd.read_csv('frozen.csv').query('j==15 and t==1').groupby('name').median()[['slope','p90']])
