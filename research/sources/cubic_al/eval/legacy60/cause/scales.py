import numpy as np,pandas as pd
a=pd.read_csv('scale_values.csv')
assert len(a)==900
def get(name):return a[[name+'_'+k for k in 'xyz']].values
bad=a.frame.isin([745,805,825,845,855,1075,1095,1195])
print('scale error',np.max(abs(get('actual')/(get('prev')*np.exp(get('f_ctrl')))-1)))
r=pd.DataFrame(dict(frame=a.frame,j=a.j,tail=bad.astype(int),rms=a.rms,power=a.power))
for m in ['f','c']:
 u=get(m+'_ctrl')
 r[m+'_gain']=np.exp(u.mean(1));r[m+'_scale']=np.exp((np.log(get('prev'))+u).mean(1));r[m+'_slope']=get(m+'_slope').mean(1)
 for attr in ['local','den','both','drop','motionblank','prevblank']:
  t=np.exp(get(m+'_'+attr)-u)-1
  r[m+'_'+attr]=100*np.mean(abs(t),1)
  r[m+'_'+attr+'_signed']=100*np.mean(t,1)
r['diff']=np.exp((get('c_ctrl')-get('f_ctrl')).mean(1))
for key in ['grad','topgrad','restgrad']:r[key]=get(key).sum(1)
r['preferC']=(np.sum((get('c_ctrl')-get('f_ctrl'))*get('grad'),axis=1)<0).astype(int)
r['preferUp']=(r.grad<0).astype(int)
r.to_csv('scale_detail.csv',index=False)
b=r[r.j<=5].groupby(['tail','j'])
print(b[['rms','power','f_gain','c_gain','f_scale','c_scale','f_slope','c_slope','diff','grad','topgrad','restgrad']].median().round(3).to_string())
print(b[['preferC','preferUp']].sum().to_string())
print(b[['f_local','f_den','f_both','f_drop','c_local','c_den','c_both','c_drop','f_den_signed','c_den_signed']].median().round(3).to_string())
print(r[(r.tail==1)&(r.j==3)][['frame','rms','power','f_gain','c_gain','grad','topgrad','restgrad','diff']].round(3).to_string(index=False))
