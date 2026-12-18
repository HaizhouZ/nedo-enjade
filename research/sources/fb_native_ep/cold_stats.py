import numpy as np
s=np.load('complement/common.npz')
for m in ['native','projected','literal',0]:
 a=[]
 for i in range(605,1201,10):
  L,ft,R,g,phi,v,tphi,P,gap,c,ct=s[f'{i}_{m}_15'].T
  a.append([1e6*np.sqrt(np.mean(phi**2)),1e6*np.sqrt(np.mean(tphi**2)),gap.sum(),L.sum(),np.sum((R-ft)*v),np.sum(ft*v+P)])
 a=np.array(a)
 if m=='native':base=a
 print(m,'med',np.median(a,axis=0),'peak gap',a[:,2].max(),'frame',605+10*np.argmax(a[:,2]),'paired ratio',np.median(a[:,:3]/base[:,:3],axis=0),'worse',np.sum(a[:,:3]>base[:,:3],axis=0))
 np.savetxt(f'complement/cold_{m}.csv',np.c_[np.arange(605,1201,10),a],delimiter=',',header='frame,normal_um,tangent_um,deficit_W,load_N,under_W,angle_W',comments='')
