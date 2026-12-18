import numpy as np,sys
for tag in sys.argv[1:]:
 a=np.load('rollout/'+tag+'.npz')
 q=a['trial'].reshape(-1,5,2601,3)
 r=q.mean(2)
 print(tag,'max position',abs(q).max(),'peak frame',np.argmax(a['stats'].reshape(len(q),-1)[:,0])+1)
 for i in [300,600,900,1200,1800]:
  print(i,'com radial',np.linalg.norm(r[i-1,:,:2],axis=1).round(3),'height',r[i-1,:,2].round(3),'extents',q[i-1].min((0,1)).round(3),q[i-1].max((0,1)).round(3))
