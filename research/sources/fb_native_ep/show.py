import csv,sys
rows=list(csv.DictReader(open('recovery_trace/summary.csv')))
for m in ('pcg','native','literal'):
 keys=sys.argv[2:] or 'alpha pre_load rec_load post_load rec_use post_use rec_gap post_gap unloaded Rup'.split()
 print(m,*keys)
 for r in rows:
  if r['method']==m and r['frame']==sys.argv[1]:
   print(r['j'],*['%.4g'%float(r[k]) if r[k] else '-' for k in keys])
