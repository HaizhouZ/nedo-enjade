from stats import *
def weak(scene,threshold=0):
 d=rows('data/weak.csv')
 for k,r in sorted(set((int(x['K']),float(x['R'])) for x in d)):
  v=[x for x in d if x['scene']==scene and int(x['K'])==k and float(x['R'])==r and int(x['t'])!=1 and float(x['peak_share'])>=threshold]
  def ratio(f,g):
   a,b=array(v,f),array(v,g)
   return np.median(a[b!=0]/b[b!=0])
  print(scene,threshold,k,r,len(v),*[float('%.3g'%j) for j in [med(v,'peak_share'),med(v,'local_N'),ratio('feature2','feature'),ratio('df2','df'),ratio('du2','du'),ratio('dy2_um','dy_um'),med(v,'dy_um'),med(v,'dy2_um'),med(v,'shift_um'),med(v,'dir_drift'),sum(array(v,'descent2'))]])
if __name__=='__main__':
 for scene in ['mesh','plane']:
  weak(scene)
  weak(scene,.25)
