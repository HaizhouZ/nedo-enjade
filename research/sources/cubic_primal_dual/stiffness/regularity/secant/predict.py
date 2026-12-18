from pathlib import Path
exec(Path('study.py').read_text().split('out=[]')[0])
dot=np.dot
rows=[]
for source in ['fb','sphere']:
 for frame in range(615,1200,20):
  with np.load(f'{source}{frame}.npz') as s:
   seq=[(s[f'key{i}'],s[f'z{i}']) for i in range(16)]
  for j in [5,10,12,13,14,15]:
   prev,mid,nxt=seq[j-2:j+1]
   both,idx,ia=np.intersect1d(mid[0],prev[0],assume_unique=True,return_indices=True)
   _,ib,ic=np.intersect1d(both,nxt[0],assume_unique=True,return_indices=True)
   raw=np.stack([prev[1][ia[ib]],mid[1][idx[ib]],nxt[1][ic]]).astype(float)
   mask=(raw[:,:,1].min(0)>1.e-7)&(raw[:,:,3].min(0)>0)&(raw[:,:,4].min(0)>0)
   t,p,l,q,w,force,kn,damp,ns=raw[:,mask,:].transpose(2,0,1)
   u=p[1]-p[0];v=p[2]-p[1]
   ref=(l[1],q[1],w[1])
   h=law(p[1],*ref,0)[3]
   keep=(law(p,l,q,w,0)[3]==h).all(0)
   for g in np.linspace(0,1,33):
    keep&=law(p.min(0)+g*np.ptp(p,axis=0),*ref,0)[3]==h
   a=0 if source=='fb' else A
   F,K,DK,_=law(p,*ref,a)
   for cut in [.2,.5,1.,2.,5.]:
    for group in (['all','ball','other','positive','middle'] if cut==.5 else ['all']):
     b=keep&(abs(u)>cut*1e-6)&(abs(v)>cut*1e-6)
     if group=='ball':b&=t[1]>0
     if group=='other':b&=t[1]==0
     if group=='positive':b&=K[1]>0
     if group=='middle':b&=(abs(v)<=2*abs(u))&(abs(u)<=2*abs(v))
     if b.sum()<6:continue
     x=force[:,b]
     r=v[b]/u[b]
     full=x[2]-x[1]
     fixed=(F[1,b]-F[0,b])*r
     same_lambda=law(p[0,b],l[1,b],q[0,b],w[0,b],a)[0]
     predictions={'zero':np.zeros_like(full),'native':(x[1]-x[0])*r,'current_lambda':(F[1,b]-same_lambda)*r,'current_all':fixed,'tangent':K[1,b]*v[b],'assembled':kn[1,b]*v[b]}
     for key,pred in predictions.items():
      den=length(full)
      rows.append(dict(source=source,frame=frame,j=j,cut=cut,group=group,n=b.sum(),pred=key,delta=rms(full),error=rms(full-pred),relative=length(full-pred)/den,flip=np.mean(pred*full<0),cos=dot(full,pred)/max(den*length(pred),1.e-30),sym=np.median(symmetric(pred,full)),bestfit=length(full-pred*dot(full,pred)/max(dot(pred,pred),1.e-30))/den))
r=pd.DataFrame(rows)
r.to_csv('predict.csv',index=False)
z=r.query('cut==0.5 and group=="all"').groupby(['source','j','pred']).median(numeric_only=True)
z.to_csv('predict_summary.csv')
print(z.xs(15,level='j').round(4).to_string())
