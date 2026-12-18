import numpy as np,csv
def rows(p):
 with open(p) as f:return list(csv.DictReader(f))
def array(v,key):return np.array([float(r[key]) for r in v])
def med(v,key):return np.median(array(v,key))
if __name__=='__main__':
 z=rows('data/aggregate.csv')
 for scene in ['mesh','plane']:
  print(scene, 'K D R n exact-zero-fixed, median df, fraction neg, dµm, dir slope, direction norm, sat grad, sat inputs, remote, remote dir')
  for key in sorted(set((r['K'],r['D'],r['R']) for r in z)):
    v=[r for r in z if r['scene']==scene and (r['K'],r['D'],r['R'])==key and int(r['t'])!=1]
    print(*key,len(v),int(sum(array(v,'fixed_f')==0)),round(med(v,'fixed_f'),4),int(sum(array(v,'neg_move')<0)),*[float('%.3g'%med(v,k)) for k in ('fixed_move','slope','vjp_direction','grad_sat_mass','input_sat_mass','remote_feature_change','remote_dir_change')])
