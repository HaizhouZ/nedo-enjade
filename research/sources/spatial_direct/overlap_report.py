import numpy as np
d=np.genfromtxt('overlap.csv',delimiter=',',names=True,dtype=None,encoding='utf8')
print(len(d),d['err'].max())
for k in d.dtype.names[2:]:
 if k.startswith(('pcg','aug','target','fb')) and k[-1:] in '1247' and '_' not in k:continue
 print(k,np.quantile(d[k],[.1,.5,.9]))
for j in ['all','01','05','15']:
 z=d if j=='all' else d[np.char.endswith(d['system'],'_'+j+'.npz')]
 print(j,len(z),'share',np.median(z['rot_share']),'weighted rot error',[(k,round(np.linalg.norm(z[k]-z['target'])/np.linalg.norm(z['target']),4)) for k in ['fb','pcg2','aug2','pcg7','aug7']])
 for k in [2,7]:
  print('win',k,np.mean(abs(z['aug'+str(k)]-z['target'])<abs(z['pcg'+str(k)]-z['target'])))
