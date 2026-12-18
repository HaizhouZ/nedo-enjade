import numpy as np, csv
a=np.load('match1.0.npz')
keep=a['keep'];frames=615+20*keep
X={'fb':np.load('fb.npy')[keep]}
for strength in ('0.0','1.0','4.0'):
 m=np.load('match'+strength+'.npz')
 assert np.array_equal(keep,m['keep'])
 X[strength]=m['x']
 assert np.array_equal(X[strength][:,0],X['fb'][:,0])
g0=X['fb'][:,0,:,2].astype('d')*1e6
mask=g0<1000.
print('frames',frames,'ground counts',mask.sum(1),'all',mask.sum())
out=[]
for key,x in X.items():
 g=x[:,:,:,2].astype('d')*1e6
 for i,k in enumerate(frames):
  d=g[i][:,mask[i]]
  m0=np.maximum(0,1000-d[0]).sum()
  for j in range(16):
   out.append([key,k,j,d.shape[1],np.median(d[j]),np.median(d[j]-d[0]),np.mean(d[j]>=1000),np.maximum(0,1000-d[j]).sum()/m0,np.maximum(0,1000-g[i,j]).sum()/m0,np.min(g[i,j]),np.mean(d[j]<905),np.mean(d[j]>=905),np.median(d[j]-d[max(0,j-1)])])
with open('paired.csv','w') as f:
 w=csv.writer(f);w.writerow('tag frame j n gap lift fraction_clear remaining all_remaining min_gap below905 clear905 step'.split());w.writerows(out)
M={}
for t in X:
 q=np.array([row[1:] for row in out if row[0]==t]).reshape(-1,16,len(out[0])-1)
 M[t]=q
 print(t,'g lift clear remaining all_remaining min below905 step')
 print(np.median(q,0)[[0,1,2,5,10,15]][:,[3,4,5,6,7,8,9,-1]].round(3))
for t in ('0.0','1.0','4.0'):
 for ref in ['fb','0.0']:
  print(t,ref,'larger lift', (M[t][:,:,4]>M[ref][:,:,4]).sum(0)[[1,2,5,15]],'lower remaining',(M[t][:,:,6]<M[ref][:,:,6]).sum(0)[[1,2,5,15]])
fb=np.genfromtxt('fb.csv',names=True,delimiter=',')
with open('ground.csv','w') as f:
 w=csv.writer(f);w.writerow('j frames chi rebuilt zero_lambda max_rel_diff active_depth_um'.split())
 for j in range(16):
  sel=fb[(fb['t']==2)&(fb['j']==j)&np.isin(fb['frame'],frames)]
  w.writerow([j,len(sel),np.median(sel['chi']),np.median(sel['rebuilt']),np.median(sel['zero_lambda']),np.max(abs(sel['rebuilt']/sel['chi']-1)),np.median(sel['dep_um'])])
