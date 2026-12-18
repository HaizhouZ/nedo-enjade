from pathlib import Path
import pandas as pd
p=Path(__file__).parent
rows=[]
for f in sorted(p.glob('*.csv')):
 if f.stem=='summary':continue
 d=pd.read_csv(f)
 r=d.pivot(index='frame',columns='j',values='mN')
 row={'case':f.stem,'fail':sum(d.status!='ok')}
 row.update({f'R{i}':r[i].median() for i in [0,1,5,15,30,200] if i in r})
 for i,j in [(5,15),(15,30),(100,200)]:
  if j in r:row[f'drop{i}_{j}']=100*(1-((r[j]/r[i])**(1/(j-i))).median())
 rows.append(row)
s=pd.DataFrame(rows)
s.to_csv(p/'summary.csv',index=False)
print(s.round(3).to_string(index=False))
