from law import *
x=pd.concat([pd.read_csv(f'raw_{t}.csv') for t in ['FFF','CCC']],ignore_index=True)
v=[pd.read_csv(f'group_{t}.csv').set_index('name') for t in ['FFF','CCC']]
v=sum(v);v.to_csv('group.csv')
print(v)
for target in ['both','C','law_hist']:
 y=x[x.FB*x[target]<0]
 print(target,len(y),'pos to negative',sum(y.FB>0))
 for h in ['hist','hist_w']:
  print(pd.crosstab(y.law*y.FB<0,y[h]*y.FB<0))
print('gap')
for k in ['FB','law','hist','hist_w','law_w','law_hist','both','C']:
 print(k,round((x[k]>0).mean(),5),sum(x[k]*x.FB<0),sum((x[k]<0)&(x.FB>0)),sum((x[k]>0)&(x.FB<0)))
print('j signs')
for key,y in x.groupby(pd.cut(x.j,[0,2,5,10,20,30]),observed=True):
 print(key,len(y),(y[['FB','law','hist','both','C']]>0).mean().round(3).values)
