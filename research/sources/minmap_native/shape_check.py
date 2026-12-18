import numpy as np,sys
for tag in sys.argv[1:]:
 q=np.load('eval/long_pos_'+tag+'.npy',mmap_mode='r').reshape(-1,5,2601,3)
 angles=np.load('eval/long_angle_'+tag+'.npy')
 X=q[...,0]+1j*q[...,1]
 def center(x):return x-x.mean(-1,keepdims=True)
 def norm(x):return np.sqrt((abs(x)**2).mean(-1))
 Y=center(X)
 corr=(Y*Y[0].conj()).mean(-1)/np.maximum(norm(Y)*norm(Y[0]),1e-12)
 for i in range(0,len(q),100):
  print(i+600,'angle',angles[i].round(1),'coherence',abs(corr[i]).round(2),'center',abs(X[i].mean(-1)).round(2),'height',q[i,:,:,2].mean(1).round(2))
