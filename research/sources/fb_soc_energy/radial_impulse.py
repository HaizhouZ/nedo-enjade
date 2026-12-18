import numpy as np,csv
a=list(csv.DictReader(open('radial_check/per_frame.csv')))
for l,h in [(601,850),(601,900),(901,1000),(1001,1050)]:
 print(l,h,'sphere ground unresolved L-diff total')
 for tag in ['pcg100','fbclip','fblinear','pcg8']:
  y=[r for r in a if r['solver']==tag];x=y[l-601:h-600]
  if not x:continue
  vals=np.array([[float(t[k]) for k in ['torque_sphere','torque_floor','torque_unresolved','torque_inertia']] for t in x]).sum(0)/300
  print(tag,vals.round(4), 'dL',round(float(x[-1]['L'])-(float(y[l-602]['L']) if l>601 else 0),4))
