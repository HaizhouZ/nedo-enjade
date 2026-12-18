from make import *
D=Path('gain')
def assess(group,frames,prefix='',tag='fb'):
 meta=json.load(open(D/f'{tag}_{group}.json'))
 sd=load(tag,frames) if set(frames).issubset(set(test+train+dev)) else None
 lines=[]
 for name,spec in meta.items():
  f=D/f'roll/{prefix}{group}_{tag}_{name}.csv'
  if not f.exists():continue
  a=pd.read_csv(f)
  if len(a)==0:continue
  b=a.pivot(index='frame',columns='j',values='R').reindex(index=frames,columns=[1,3,5,10,15,30,50,100,150,200])
  ok=b[200].notna().sum()
  if ok!=len(frames) and len(a.query('status!="ok"'))+ok!=len(frames):continue
  u=np.asarray(spec['controller'])
  if sd is not None:
   if "gain" in spec:
    pivot,delta=spec["gain"]
    gamma=np.exp(delta*np.maximum(sd["v"][:,:,0,0]-np.log(pivot),0.));gamma[:,0]=1
    gg=sd["G"];w=np.array(spec["weight"][0])[None,None]*gains(sd,spec["controller"])[...,None]*gamma[:,:,None,None]
    z=(2*(w*gg[...,1:,0]).sum((-1,-2))-np.einsum("...i,...ij,...j->...",w,gg[...,1:,1:],w).sum(-1))/gg[...,0,0].sum(-1)
   else:z,c=score(sd,spec)
   q=z[:,:15].mean();allfit=z.mean()
  else:q=allfit=np.nan
  lines.append([name,u[0,0],u[3,0],ok,q,allfit,b[3].median(),b[15].median(),b[15].quantile(.9),b[15].max(),b[200].median(),b[200].quantile(.9),b[200].max(),b[200].get(1075,np.nan)])
 t=pd.DataFrame(lines,columns='name beta gamma n fit15 fit200 r3 r15 p15 max15 r200 p200 max200 f1075'.split())
 if t.empty:return t
 t['cost']=np.where(t.n==len(frames),np.exp(np.log(t[['r15','p15','r200','p200','max200']])@np.array([.35,.25,.15,.10,.15])),np.inf)
 t.to_csv(D/f'{prefix}{group}_{tag}.csv',index=False)
 return t
if __name__=='__main__':
 for frames,prefix in [(dev,''),([890,1075,1095,1110],'diag_')]:
  t=assess('grid',frames,prefix)
  print(t.round(3).to_string(index=False))
