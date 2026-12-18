import numpy as np,json,sys
sys.path.insert(0,'.')
from prune import *
d=load('fb',train)
ld=np.log(d['sd'][:,1:15,0]).mean()
lg=d['v'][:,1:15,0,0].mean()
np.savetxt('gain/pivot.txt',[ld,lg])
print('pivot',np.exp(ld),np.exp(lg))
base=json.load(open('fb_test.json'))['b85g12n12']
def modify(b,g,offset=0.,cold=1.):
 a=np.array(base['controller'])
 a[1]+=(a[0]-b)*ld+(a[3]-g)*lg+offset
 a[2]+=np.log(cold)
 a[0]=b;a[3]=g
 return {**base,'controller':a.tolist()}
if __name__=='__main__':
 configs={f'b{b}g{g}':modify(.01*b,.01*g) for g in [12,0,6,18,24] for b in [85,75,97]}
 Path('gain/fb_grid.json').write_text(json.dumps(configs))
