from smooth_report import *
for name in ['old','embed']:
 z=pd.read_csv(d/f'smooth_{name}.csv')
 assert z.shape[0]==1200
 a=z[z.j==15].pivot(index='frame',columns='mode',values='R')
 print(name,'largest RHS reconstruction error mN',z.check.max(),'above 100',(a>100).sum().to_dict())
 print(a.loc[a.raw.nlargest(8).index].round(2).to_string())
 print(((a.div(a.raw,axis=0)-1)*100).abs().median())
