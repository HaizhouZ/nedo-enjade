from inspect_step import aggregate
from stats import array
import numpy as np
def data():
    z=aggregate('data/optimizer_split.csv')
    assert len(z)==540
    for s in ('all','sat','regular'):
        states=[(i,t) for k,i,t in z if k=='baseline' and (s=='all' or (z[k,i,t]['slope']<.02)==(s=='sat'))]
        for tag in ('baseline','tail6','leaky6'):
            v=[z[tag,i,t] for i,t in states]
            a=lambda k:array(v,k)
            full=a('merit')
            p=a('peak_merit');d=a('dir_merit')
            assert max(abs(a('dir_head_s')))<1e-18 and max(abs(a('dir_head_d')-a('peak_head_d')))<1e-16
            shared_s=p-d-a('peak_head_s')
            shared_d=d-a('peak_head_d')
            conflict=(p>=0)&(d<0)
            def down(y):return int(sum(y<0))
            yield dict(pop=s,tag=tag,n=len(v),full=down(full),direction=down(d),scale=down(p-d),both=down(p),
                cancelled=int(sum(conflict)),scale_head_larger=int(sum(conflict&(abs(a('peak_head_s'))>abs(shared_s)))),
                shared_larger=int(sum(conflict&(abs(a('peak_head_s'))<abs(shared_s)))),
                no_scale_params=down(p-a('peak_head_s')),no_scale_params_full=down(full-a('full_head_s')),
                no_shared_params=down(p-shared_d-shared_s),no_shared_params_full=down(a('full_head_s')+a('full_head_d')),
                no_scale_backward=down(a('peak_freeze_s')),no_scale_backward_full=down(a('full_freeze_s')),
                fresh=down(a('peak_new')),fresh_d=down(a('dir_new')),fresh_scale=down(a('peak_new')-a('dir_new')),
                fresh_no_scale_backward=down(a('peak_freeze_s_new')),fresh_no_scale_backward_full=down(a('full_freeze_s_new')),
                delta_full=float(np.median(full)),delta_without_s=float(np.median(full-a('full_head_s'))))
if __name__=='__main__':
    import json
    table=list(data())
    for v in table:
        if v['pop']!='regular' and v['tag']!='leaky6':print(v)
    with open('data/head_effect.json','w') as f:json.dump(table,f,indent=2)
