import json,sys,numpy as np
for name in sys.argv[1:]:
 a=[json.loads(l) for l in open(name+'/train.jsonl')];a=a[-sum(x['step']>=1 for x in a):]
 a=a[max(i for i,x in enumerate(a) if x['step']==1):]
 print(name,a[-1]['step'],'s',round(a[-1]['seconds'],3),'step/s',round(a[-1]['step']/a[-1]['seconds'],1),'100+',round((a[-1]['step']-100)/(a[-1]['seconds']-a[1]['seconds']),1) if len(a)>2 else None)
 for i in range(0,len(a)-1,6):
  print(a[i+1]['source'],[round((y['seconds']-x['seconds'])*1000/(y['step']-x['step']),2) for x,y in zip(a[i:i+6],a[i+1:i+7])])
