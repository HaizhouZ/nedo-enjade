from pathlib import Path
import numpy as np,pandas as pd
d=Path(__file__).resolve().parent
def get(f):
 z=np.load(d/'fbtrace15'/f'{f}.npz')
 x=pd.read_csv(d/'cross.csv',index_col=0)
 y=x.query('frame==@f and changes==5')
 a=[]
 for j in range(5,16):
  idx=pd.Index(z['key'+str(j)]).get_indexer(y.index)
  k,p,l,c,*_=z['v'+str(j)][idx].astype('d').T
  v=l*c*1e6;g=np.minimum(float(z['width'])*1e6,float(z['inv'])*v)-p*1e6
  a.append(np.array([g,v,k*c,p*1e6]))
 return y.index.to_numpy(),np.stack(a,axis=-1)
if __name__=='__main__':
 for f in [845,805]:
  idx,a=get(f)
  for key,(g,v,k,p) in zip(idx,a.transpose(1,0,2)):
   if -65<g[0]<-15 and v.max()<1200 and v.max()/v.min()>2 and g.max()>3 and g.min()>-70 and k[0]<30 and v[-1]>v[0]:
    print(f,key,g.round(1),v.round(),k[[0,-1]].round(1))
