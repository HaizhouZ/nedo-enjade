from assess import *
out={'baseline':base}
for stage in ['grid','hinge','transfer']:
 configs=json.load(open(D/f'fb_{stage}.json'))
 a=assess(stage,dev)
 b=assess(stage,[890,1075,1095,1110],'diag_')
 assert len(a)==len(b)==len(configs)
 a=a[a.n==10].sort_values('cost')
 print(stage,a.iloc[:3][['name','cost','r15','p15','r200','max200']])
 if stage=='grid':cutoff=float(a.cost.min())
 if stage!='grid' and a.cost.min()<cutoff:
  k=a.iloc[0]['name']
  out[k]=configs[k]
print(list(out))
Path('gain/fb_compare.json').write_text(json.dumps(out,indent=2))
