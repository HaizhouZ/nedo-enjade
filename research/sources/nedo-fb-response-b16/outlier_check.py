import torch
for k in range(6):
 d=torch.load(f'debug1/outlier_{k}.pt',map_location='cpu',weights_only=False)
 if k==0:
  print('source',d['source'],d['n'],'numels',len(d['s']),'q',d['q'],'w',d['w'],[(list(x.shape),float(x.abs().max())) for x in d['plane'] if x.numel()])
 lam=d['st'][:,:3].double();n=d['st'][:,4:7].double();tx=d['data'];P=d['P']
 force=lam.norm(dim=1)
 j=force.argmax()
 print(k,len(force),'max lambda',float(force.max()),'bulk',float(d['bulk'].abs().max()),'post',float(d['post'].abs().max()),'B',float(d['B'][:,:3].abs().max()))
 print('slot',int(d['s'][j]),'n',n[j].tolist(),'norm',float(n[j].norm()),'L',lam[j].tolist(),'mu',float(tx[j,12]),'c',float(d['c'][j]),'same',bool(d['same'][j]))
 if k==5:
  print('state',d['st'][j],'data',tx[j],'coeff',P[j],P[j,:4].view(torch.int32),'B',d['B'][j],'old',d['old'][j])
  print('abs normal range',n.norm(dim=1).amin(),n.norm(dim=1).amax(),'c range',d['c'].amin(),d['c'].amax())
