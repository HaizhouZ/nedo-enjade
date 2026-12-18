import numpy as np,sys
sys.path.append('../slip')
from moment import calc
for tag in sys.argv[1:]:
 d=np.load(tag+'.npz')
 ls=d['ls'].reshape(-1,5,3)[600:]
 print(tag,len(ls),str(d['error'])[:180])
 if len(ls)==600:
  print('reduced', (ls[:,:,2]<1).sum(0),'different',(ls[:,:,0]>1e-9).sum(0),'max magnitude error',abs(ls[:,:,0]/ls[:,:,1]-(1-ls[:,:,2])).max())
  a,L,R,ang=calc(tag)
  print('angle',ang[-1],'impulse gap',a[:,-1,:2,8].sum()/300-L[-1]+L[0])
