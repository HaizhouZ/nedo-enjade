from calc import *
import sys
outrows=[];coef={}
def calc(law,k,T,G):
 assert np.isfinite(G).all() and np.allclose(G[:,:,0,0],1)
 for name,v in templates.items():
  a=sub(G,v)
  oracle=score(a,fit(a))[0]
  if T is None:
   t=a.mean(1)
   W=fit((t.sum(0)-t)/(len(t)-1))
   fixed=score(a,W[:,None,:])[0]
   sched=score(a,fit((a.sum(0)-a)/(len(a)-1)))[0]
  else:
   t=sub(T,v)
   W=fit(t.mean((0,1)))
   fixed=score(a,W)[0]
   sched=score(a,fit(t.mean(0)))[0]
  coef[f'{law}_{k}_{name}']=W.tolist()
  outrows.append(dict(law=law,model=k,rule=name,n=len(G),fixed=fixed.mean(),scheduled=sched.mean(),oracle=oracle.mean(),mederror=np.median(np.sqrt(np.maximum(0,1-fixed)).mean(1)),neg=(a[:,:,0,1]<0).mean(),positive=(np.maximum(0,a[:,:,0,1])**2/a[:,:,1,1].clip(1e-60)).mean()))
 print(law,k,len(G),flush=True)
def sphere(k,law,active):
 if active:
  L=lambda i:np.stack([np.load(root/f'active/{law}_{k}_{j}.npy') for j in range(605+10*i,1201,20)])
  calc('active_'+law,k,L(0),L(1))
 else:
  def read(j):
   p=root/f'{law}_{k}_{j}.npy'
   if not p.exists() and k in refs and law=='cubic':p=root.parent/f'cubic{k}_{j}.npy'
   return np.load(p)[:15]
  calc('six_'+law,k,None,np.stack([read(j) for j in [60,180,540,720,930,1140]]))
job=sys.argv[1]
if job=='sphere':
 for k in allpaths:
  sphere(k,'cubic',False)
  if k in [*refs,'hard_w96d1','w96d1']:
   sphere(k,'hard',False)
   for law in ['hard','cubic']: sphere(k,law,True)
elif job=='common':
 for k in allpaths:calc('FB',k,panel(k,train),panel(k,held))
else:
 for k in versions:calc('native',k,panel(k,train,k),panel(k,held,k))
r=pd.DataFrame(outrows)
assert np.isfinite(r[['fixed','scheduled','oracle']]).all().all() and (r.oracle>=r.fixed-1e-6).all()
r.to_csv(job+'.csv',index=False)
(root/f'{job}_weights.json').write_text(json.dumps(coef,indent=1))
