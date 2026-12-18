import numpy as np,pandas as pd,glob
df=pd.read_csv('native_derivative.csv')
p=['cloth','ball','ground']
goal=df[df.frame%20==5].groupby('group').krms.median().loc[p].values
print(goal)
X=[]
for file in glob.glob("rms_*.csv"):
 z=pd.read_csv(file)
 s=z[z.j==15].median()[[k+'_rms' for k in p]].values
 X.append((np.max(abs(np.log(s/goal))),file,s))
for e,f,x in sorted(X):print('%.3f'%e,f,x.round(1))
