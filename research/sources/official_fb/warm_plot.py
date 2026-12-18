import numpy as np,json
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
d=json.load(open('warm/results.json'));a=d['curves']
fig,(ax,bx)=plt.subplots(1,2,figsize=(10.8,4.5),layout='constrained',gridspec_kw={'width_ratios':[1,1.45]})
for k,label,c in [('cold','Reset both','#d4512b'),('history_only','Gradient + update only','#df9d38'),('scale_only','Scale only','#4665af'),('warm','Full history','#007861')]:
 r=np.array(a[k])
 print(k,'first below initial',np.where(r<r[0])[0][:1], 'first tenth',np.where(r<r[0]/10)[0][:1], 'drop 15,30,200',r[0]/r[[15,30,200]],'first peak',r[:31].max())
 for axis,m in [(ax,30),(bx,200)]:
  axis.semilogy(r[:m+1],c=c,label=label,lw=1.7)
  axis.set(xlabel='Outer iteration',xlim=(0,m));axis.grid(alpha=.2)
ax.set_ylabel('Free-vertex RHS RMS')
ax.set_title('First 30 iterations');bx.set_title('Full solve');bx.legend(frameon=False)
fig.suptitle('FB 500k     /     rotating sphere, frame 720     /     10 previous frames at 15 iterations each')
fig.savefig('warm/comparison.png',dpi=155)
print('repeat max',np.max(np.abs(np.array(a['warm'])-a['repeat'])))
