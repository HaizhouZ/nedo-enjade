import csv,numpy as np
r=list(csv.DictReader(open("hyper.csv")))
for hz in [30,60,120,240,300,480]:
 def get(ctx,stiff=1,method="net"):
  rows=sorted([x for x in r if int(x['hz'])==hz and int(x['context'])==ctx and x['method']==method and abs(float(x['stiffness_multiplier'])-stiff)<1e-8],key=lambda x:int(x['frame']))
  return np.array([[float(x[f'mm{i}']) for i in range(51)] for x in rows])
 a=get(hz);b=get(300);c=get(60);p=get(hz,method='pcg')
 if not len(a):continue
 print(hz,len(a),'med mm 10,20,30,50',np.median(a[:,[10,20,30,50]],0),'q',np.round([np.median((a[:,j]/a[:,i])**(1/(j-i))) for i,j in [(10,20),(20,30),(30,50)]],4))
 print('ctx300 wins',sum(b[:,-1]<a[:,-1]),'ctx60 wins',sum(c[:,-1]<a[:,-1]),'ctx300 vs real paired diff',np.median(a[:,-1]-b[:,-1]),'pcg 1/2/5/10/50',np.median(p[:,[1,2,5,10,50]],0))
