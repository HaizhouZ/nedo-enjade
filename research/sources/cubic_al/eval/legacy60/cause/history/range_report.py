exec(open('isolate_report.py').read().split('rows=[]')[0])
rows=[]
for k in 'FC':
 d=np.load('range_'+k+'.npz')
 for n in d:
  for i,g in enumerate(d[n]):
   rows.append([k,int(n),i,*metrics(g)])
u=pd.DataFrame(rows,columns='model vertices trial frame_cos group_cos contrast_pct first trace'.split())
u.to_csv('pool_range.csv',index=False)
print(u.groupby(['model','vertices']).median().round(4))
print(u.groupby(['model','vertices']).contrast_pct.quantile([.1,.9]).unstack().round(3))
