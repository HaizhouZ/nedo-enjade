import numpy as np
a=np.genfromtxt('exact.csv',delimiter=',',names=True,dtype=None,encoding='utf8')
b=np.genfromtxt('path.csv',delimiter=',',names=True)
print('force err',np.quantile(b['err'],[.5,.95,1]))
m=a['kind']=='merit';p=~m
def comp(x):
 z=x[m]-x[p]
 print(np.median(x[p]),np.median(x[m]),np.median(z),sum(z>0),sum((z>0)&(a['rhs'][m]>a['rhs'][p])))
for key in ['integrated12','integrated','prior12','prior']:
 print(key);comp(a['merit']-a['neg_t']+b[key])
for key in ['L0','L1','prior','integrated']:
 print(key);comp(b[key])
print('frozen post');comp(a['integral32'])
for k in ['prior','integrated']:
 print(k,'full normal removed');comp(a['bulk']+b[k])
