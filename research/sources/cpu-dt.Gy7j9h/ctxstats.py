import numpy as np,glob,csv
d=[r for p in glob.glob('ctx-*.csv') for r in csv.DictReader(open(p))]
for ck in ['base','online']:
 def vals(hz,ctx,stiff):
  a=sorted([r for r in d if r['ck']==ck and int(r['hz'])==hz and int(r['context'])==ctx and float(r['stiffness_multiplier'])==stiff],key=lambda r:int(r['frame']))
  return np.array([[float(r[k]) for k in ['kappa','force50','force100','force200','mm50','mm200']] for r in a])
 for h,c,s in [(30,30,1),(30,300,1),(300,300,1),(300,30,1),(30,30,.01),(30,300,.01)]:
  x=vals(h,c,s)
  if len(x):print(ck,h,c,s,len(x),np.median(x,0))
 a,b=vals(30,30,1),vals(30,300,1)
 if len(a)==len(b) and len(a):
  print('wins',np.sum(b<a,0),'frame forces',np.round(np.stack([a[:,3],b[:,3]],1),7))
