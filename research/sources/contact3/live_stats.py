import csv
a={(r['method'],int(r['remove']),int(r['i'])):r for r in csv.DictReader(open('live720.csv'))}
for i in [1,5,15,30]:
 def delta(m):return float(a[m,0,i]['angle'])-float(a[m,1,i]['angle'])
 for m in ['direct','NeDO','BJhalf','BJ']:
  if (m,0,i) in a and (m,1,i) in a and ('direct',1,i) in a:print(i,m,'microradians, %, post',round(delta(m)*1e6,5),round(delta(m)/delta('direct')*100,2) if abs(delta('direct'))>1e-9 else None,a[m,0,i]['post'])
