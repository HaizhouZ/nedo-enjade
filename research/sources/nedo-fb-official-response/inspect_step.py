from stats import *
from collections import defaultdict
def aggregate(path="data/optimizer_step.csv"):
    result={}
    groups=defaultdict(list)
    for line in rows(path):
        groups[(line['tag'],int(line['frame']),int(line['t']))].append(line)
    for key,v in groups.items():
        assert len(v)==2
        result[key]={k:float(array(v,k).mean()) for k in v[0] if k not in ('tag','window')}
    return result
if __name__=='__main__':
    z=aggregate()
    for cat in ['all','saturated','unaffected',5,10,15]:
        ids=[(i,t) for k,i,t in z if k=='baseline' and (cat=='all' or cat==t or (cat=='saturated' and z[k,i,t]['slope']<.02) or (cat=='unaffected' and z[k,i,t]['slope']>=.02))]
        for key in ['baseline','tail6','leaky6']:
            v=[z[key,i,t] for i,t in ids]
            print(cat,key,len(v),'total,new,sgd,peak,newPeak,sgdPeak',*[(int(sum(array(v,m)<0)),float('%.3g'%med(v,m))) for m in ['merit','full_new','full_sgd','peak_merit','peak_new','peak_sgd']])
    print('max',max(v['output_error'] for v in z.values()))
