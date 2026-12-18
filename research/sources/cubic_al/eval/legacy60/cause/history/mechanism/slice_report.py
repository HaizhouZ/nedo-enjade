from summary import *
for tag in 'FC':
 a=pd.read_csv('subset_'+tag+'.csv')
 x=a[a.j==15]
 r=x.pivot(index='frame',columns='arm',values='R')
 z=a[(a.j==3)&(a.arm=='base')].set_index('frame')
 r['nodes']=z.nverts
 r['gradIn']=z.gpatch*1000
 r['gradOut']=(z.g-z.gpatch)*1000
 r['share']=100*(x[x.arm=='base'].set_index('frame').patchR/r.base)**2
 print(tag,r.loc[bad].round(2).to_string())
 print(x.groupby('arm').R.agg(['size','median',lambda s:s.quantile(.9),lambda s:(s>100).sum()]).round(2))
 print('tail med',r.loc[bad].median().round(2).to_dict())
 print('matched',a.groupby(['frame','arm']).nverts.first().unstack().nunique(axis=1).value_counts())
 r.to_csv('slice_'+tag+'.csv')
