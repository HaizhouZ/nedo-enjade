import numpy as np
a=np.genfromtxt('block_split.csv',delimiter=',',names=True)
print(len(a),a['err'].max(),a['rowerr'].max(),np.median(a['singular']))
assert len(a)==360
tags=[k[:-4] for k in a.dtype.names if k.endswith('_rot')]
for j in [0,1,5,15]:
 x=a if not j else a[a['outer']==j]
 print(j,'rot%,work%,gain%,optimal%,descent%,rot error RMS%,median gain diff vs BJ, wins')
 for tag in tags:
  r=x[tag+'_rot'];w=x[tag+'_work'];g=x[tag+'_gain'];t=x['exact']
  print(tag,np.round([100*r@t/(t@t),100*np.median(w/x['work']),100*np.median(g),100*np.median(x[tag+'_best']),100*np.mean(g>0),100*np.linalg.norm(r-t)/np.linalg.norm(t),100*np.median(g-x['full_gain']),sum(g>x['full_gain'])],3))
