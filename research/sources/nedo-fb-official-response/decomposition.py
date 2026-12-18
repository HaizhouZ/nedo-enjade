from inspect_step import aggregate
from stats import array
import numpy as np
def summarize():
    z=aggregate()
    for sel in ('saturated','other','all'):
        states=[(fr,t) for k,fr,t in z if k=='baseline' and (sel=='all' or (z[k,fr,t]['slope']<.02)==(sel=='saturated'))]
        for k in ('baseline','leaky6','tail6'):
            v=[z[k,fr,t] for fr,t in states]
            for mode in ('merit','new','sgd'):
                d=array(v,'dir_'+mode)
                allv=array(v,'peak_'+mode)
                a=allv-d
                print(sel,k,mode,len(v),'D S total down',int(sum(d<0)),int(sum(a<0)),int(sum(allv<0)),'S cancels D',int(sum((d<0)&(allv>0))), 'D small',int(sum(abs(d)<abs(a))), 'med',*[float('%.3g'%np.median(x)) for x in [d,a,allv]])
if __name__=='__main__':summarize()
