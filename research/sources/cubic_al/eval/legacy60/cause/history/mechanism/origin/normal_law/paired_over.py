import numpy as np,pandas as pd
get=lambda law:np.vstack([np.load('over_'+net+net+net+'_'+law+'.npy').reshape(-1,11) for net in 'FC'])
f,c=get('F'),get('C')
def cross(x,eps):
 z=x[:,6:10]
 return (x[:,2]<0)&(z[:,0]<0)&(z[:,-1]>0)&(np.diff(z,axis=1)>=0).all(1)&(z[:,eps]>0)
out=[]
for label,m in [('both',np.ones(len(f),dtype=bool)),('F_traj',np.arange(len(f))<2400),('C_traj',np.arange(len(f))>=2400)]:
 for j in [3,2,1]:
  iF=f[:,5]>0;iC=c[:,5]>0
  net=lambda w: (m&iF&~iC&w).sum()-(m&iC&~iF&w).sum()
  test=cross(f,j)|cross(c,j)
  print(label,j, 'raw',net(m),'bracket',net(test),'remaining',net(~test),(m&iF&~iC&test).sum(),(m&iC&~iF&test).sum())
  out.append([label,j,net(m),net(test),net(~test),(m&iF&~iC&test).sum(),(m&iC&~iF&test).sum()])
ips=(f[:,2]<0)&(c[:,2]<0)&(c[:,6]<0)&(f[:,6]<0)&(np.diff(f[:,6:10],axis=1)>0).all(1)&(np.diff(c[:,6:10],axis=1)>0).all(1)
print('paired both pre',sum(ips),sum(ips&iF&~iC),sum(ips&iC&~iF))
pd.DataFrame(out,columns=['source','which','net','crossing','other','FB_only','cubic_only']).to_csv('paired_over.csv',index=False)
