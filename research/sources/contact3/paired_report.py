import numpy as np
a=np.genfromtxt('paired_load.csv',names=True,delimiter=',',encoding='utf8',dtype=None)
print(len(a))
for j in [0,1,2,3,5,10,15]:
 b=a[a['iter']==j];p=b[b['method']=='pcg'];f=b[b['method']=='fb']
 assert np.array_equal(p['frame'],f['frame'])
 for x in [p,f]:
  print(j,x['method'][0],*[round(np.median(x[c]),6) for c in a.dtype.names[3:]],'mean torque',round(x['dual_torque'].mean(),6))
 print('PCG lower',*[round(np.mean(p[c]<f[c]),3) for c in ['mismatch','slip_in','rms']])
z=np.genfromtxt('friction_line.csv',names=True,delimiter=',',encoding='utf8',dtype=None)
for j in (1,5,15):
 x=a[(a['method']=='fb')&(a['iter']==j-1)]
 y=z[(z['kind']=='local')&(z['load']=='dual')&(z['outer']==j)][:len(x)]
 print(j,'matched',np.max(abs(x['incoming']-y['normal_sum'])),np.median(abs(x['incoming']-y['normal_sum'])))
for j in [1,5,15]:
 b=a[a['iter']==j];p=b[b['method']=='pcg'];f=b[b['method']=='fb']
 for t in [p,f]:
  print(j,t['method'][0],'weighted slip',t['incoming']@t['slip_in']/t['incoming'].sum(),'mean angle urad',t['angle'].mean()*1e6,'median urad',np.median(t['angle'])*1e6,'abs torque',abs(t['dual_torque']).mean())
 print('win counts',*[sum(p[c]>f[c]) for c in ['dual_torque','incoming','angle']],sum(p['slip_in']<f['slip_in']),sum(p['mismatch']<f['mismatch']))
