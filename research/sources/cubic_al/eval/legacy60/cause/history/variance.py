import numpy as np,pandas as pd
d=pd.read_csv('dir_sat.csv').query('arm=="base"')
rows=[]
def stat(name,j,s,u):
 v0=np.var(s)+np.var(u); v=np.var(s+u)
 rows.append([name,j,np.std(s),np.std(u),np.std(s+u),np.corrcoef(s,u)[0,1],100*(1-v/v0)])
for j,g in d.groupby('j'):
 if j==1:continue
 stat('FB live',j,np.log(g.sz),np.log(g.rmsd))
prev=np.log(d.query('j==2').sz.values)
for key in ['F60000','C60000','F70000','C70000','F500000','C500000']:
 z=np.load('sensitivity_'+key+'.npz')['z']
 stat(key,3,prev+z[:,0],z[:,1])
r=pd.DataFrame(rows,columns='model j scale_sd dir_sd log_step_sd corr variance_drop_pct'.split())
print(r.round(3).to_string(index=False));r.to_csv('variance.csv',index=False)
for law in 'FC':
 a=pd.read_csv('mechanism/origin/normal_law/timecourse/two_'+law+'.csv')
 b=pd.read_csv('mechanism/origin/normal_law/timecourse/four_'+law+'.csv')
 for src,x in [('two',a),('four',b)]:
  x['ls']=np.log(x.gain);x['s']=x.groupby(['ck','id',(x.step-1)//10]).ls.cumsum()
  x['u']=np.log(x.dz)-x.s
  vals=[]
  for (k,j),q in x.query('ok==1 and j>=2').groupby(['ck','j']):
   s,u=q.s,q.u
   vals.append([law,src,k,j,np.corrcoef(s,u)[0,1],100*(1-np.var(s+u)/(np.var(s)+np.var(u)))])
  v=pd.DataFrame(vals,columns='law scene step j corr drop'.split())
  print(law,src,'median',v[['corr','drop']].median().to_dict(),'negative',sum(v['corr']<0),len(v))
  v.to_csv('variance_'+law+'_'+src+'.csv',index=False)
