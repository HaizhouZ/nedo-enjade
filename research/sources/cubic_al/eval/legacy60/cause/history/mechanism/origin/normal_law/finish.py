from law import *
from glob import glob
r=[]
for f in sorted(glob('feedback*.npz')):
 a=np.load(f)
 g,s=a['gains'],a['signals'].reshape(-1,2)
 _,ck,k=Path(f).stem.split('_')
 r.append([ck,k,g[1:].mean(),g[-1].mean(),(s[:,0]*s[:,1]<0).sum(),(s[:,0]>0).sum()-(s[:,1]>0).sum()])
t=pd.DataFrame(r,columns=['ck','case','avg','end','flips','net'])
t.to_csv('training.csv',index=False)
print(t.pivot(index='case',columns='ck',values='avg').round(4))
q=pd.concat([pd.read_csv('sample_'+f+'.csv') for f in ['FFF','CCC']])
r=[]
for k in q.columns[1:]:
 x=q[k];y=q.FB
 r.append((k,len(x),sum((y>0)&(x<0)),sum((y<0)&(x>0)),(x>0).mean(),x.mean(),sum(np.sign(x)!=np.sign(y))))
p=pd.DataFrame(r,columns=['case','total','shrink_to_grow','grow_to_shrink','shrink_fraction','avg_signal','changed'])
print(p.iloc[:9].round(4).to_string(index=False))
p.to_csv('summary.csv',index=False)
