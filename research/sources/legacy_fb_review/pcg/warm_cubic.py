from pathlib import Path
from paired import *
dest=Path(__file__).resolve().parent
src=(D/'paired.py').read_text()
assert src.count(' start=max(')==1
src=src.replace(' start=max(0,int(np.ceil(np.log2(max(1.,float(A.norm(dx).max())/.002)))))',' start=0')
src=src.replace('from run import *','').replace("write('paired_'+mode,rows);write('linear_'+mode,checks)","write_local('warm_cubic_'+mode,rows);write_local('warm_linear_'+mode,checks)")
def write_local(p,rows):
 with (dest/(p+'.csv')).open('w') as f:
  wr=csv.DictWriter(f,fieldnames=list(rows[0]));wr.writeheader();wr.writerows(rows)
assert 'start=0' in src
exec(compile(src,'<cubic 100 warm>','exec'))
