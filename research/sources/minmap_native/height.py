from pathlib import Path
import numpy as np,sys
for path in ['minmap_15x20','minmap_5x100',*sys.argv[1:]]:
 if path.isdecimal():
  q=np.load(f'eval/long_pos_{path}.npy',mmap_mode='r')
 else:
  q=np.load('rollout/'+path+'_settled.npz')['trial'][599:1800]
 q=q.reshape(-1,5,2601,3)
 z=q[:,:,:,2].mean(-1)
 d=np.linalg.norm(q[:,:,:,:2].mean(2),axis=-1)
 print(path,'last',len(q)+599,'min-max z at 1200 (or last)',z[min(600,len(z)-1)].min(),z[min(600,len(z)-1)].max(),'last',z[-1].min(),z[-1].max(),'overall z max',z.max(),'max horiz',d.max())
 np.savetxt('eval/heights_'+path+'.csv',np.c_[np.arange(len(q))+600,z,d],delimiter=',',header='frame,z1,z2,z3,z4,z5,r1,r2,r3,r4,r5',comments='')
