import pandas as pd
from pathlib import Path
p=Path(__file__).resolve().parent
rows=[]
for s in [50,75,100,125,150]:
 a=pd.read_csv(p/f'net{s}.csv')
 assert len(a)==360 and a.status.eq('ok').all()
 r=a.pivot(index='frame',columns='j',values='mN')
 assert r.index.tolist()==list(range(615,1200,20)) and not r.isna().any().any()
 row={'scale':s,**{f'R{j}':r[j].median() for j in r}}
 for i,j in [(5,15),(10,15),(15,30),(30,50),(50,100),(100,200)]:
  q=(r[j]/r[i])**(1/(j-i))
  row[f'q{i}_{j}']=q.median()
  row[f'up{i}_{j}']=int((q>1).sum())
  row[f'rate{i}_{j}']=100*(1-q.median())
 row['weaker']=(((r[200]/r[100])**.01)>((r[15]/r[5])**.1)).sum()
 row['drop100_200']=100*(1-(r[200]/r[100]).median())
 rows.append(row)
d=pd.DataFrame(rows)
d.to_csv(p/'summary.csv',index=False)
print(d['scale R3 R5 R15 R50 R100 R200 rate5_15 rate10_15 rate15_30 rate30_50 rate50_100 rate100_200 up100_200 weaker drop100_200'.split()].round(3).to_string(index=False))
