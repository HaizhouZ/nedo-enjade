import numpy as np
a=np.genfromtxt('friction_line.csv',names=True,delimiter=',',encoding='utf8',dtype=None)
for load in ['dual','force']:
 for kind in ['local','spin']:
  for j in [1,5,15,0]:
   b=a[(a['load']==load)&(a['kind']==kind)&((a['outer']==j)|(j==0))]
   print(load,kind,j,len(b), ' '.join('%s=%.4g'%(c,np.nanmedian(b[c])) for c in ('fb','pot','full_fb','full_pot','force_only','curve_only','fraction')), 'win,lose,tie',*[sum(z) for z in (b['full_pot']>b['full_fb'],b['full_pot']<b['full_fb'],b['full_pot']==b['full_fb'])], 'P>L',sum(b['P']>b['L']),'negscale',sum(b['scale']<0))
