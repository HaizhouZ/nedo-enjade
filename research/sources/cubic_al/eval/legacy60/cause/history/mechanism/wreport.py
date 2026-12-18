from summary import *
l=[]
for tag in ['FF','CF','FC','CC']:
 t=pd.read_csv('witness_'+tag+'.csv')
 for k,v in t.groupby('frame'):
  r=v.iloc[-1]
  reset=np.r_[True,np.diff(v.j)>1]
  pred=0.
  for i,u in enumerate(v.itertuples()):
   if reset[i]:pred=0
   if tag[0]=='C':pred=5e5*max(np.sqrt(pred/5e5)+(u.p-u.move)*1e-6,0.)**2
   else:pred=max(0,pred+u.F-u.old-u.K*u.move*1e-6)
  l.append(dict(tag=tag,frame=k,n=len(v),j=r.j,R=r.R,L15=r.L15,pred=pred,abs_error=abs(pred-r.L15),single=r.single,rest=r.rest,dot=r['dot'],defect=r.R**2-r.single**2-r.rest**2-2*r['dot'],peak=v.old.max()))
s=pd.DataFrame(l);s.to_csv('witness_table.csv',index=False)
z=s[s.frame.isin(bad)]
print(z[z.tag.isin(['FF','CF'])][['tag','frame','n','j','R','L15','pred','abs_error','single','rest']].round(3).to_string(index=False))
print(z.groupby('tag')[['R','L15','pred','abs_error','rest']].median())
print(s['defect'].abs().max())
