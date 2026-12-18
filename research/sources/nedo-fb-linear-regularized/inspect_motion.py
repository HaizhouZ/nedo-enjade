from results import *
from collections import Counter
def describe(p):
 rows=list(csv.DictReader(p.open()))
 print(p,len(rows),'failed at',Counter(r['outer'] for r in rows if r['valid']=='False').most_common(4))
 for k in [1,2,3,5,15]:
  rs=[x for x in rows if int(x['outer'])==k]
  if not rs:continue
  def m(f):return '%.3g'%pct([float(r[f]) for r in rs])
  print(k,len(rs),' '.join(m(f) for f in 'sx_mm sy_mm sz_mm ux uy uz move_mm move_ratio edge_ratio'.split()))
if __name__=='__main__':
 for p in sys.argv[1:]:describe(P(p))
