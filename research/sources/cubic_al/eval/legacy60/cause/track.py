from pathlib import Path
exec(Path(__file__).with_name('heads.py').read_text().rsplit('exec(compile',1)[0])
src=src.replace(" from nedo.nn.network import node_features", """
 import csv
 routes={}
 with open(dest/'head_FF.csv') as f:
  for t in csv.DictReader(f):
   if int(t['j'])==15 and float(t['R'])>100:
    routes[int(t['frame'])]=(int(float(t['k0'])),int(float(t['k1'])))
 assert len(routes)==8
 def track(k):
  rows=view(h.rows)[0,:int(status[0,1])].long();rows=rows[rows>=0]
  keys=view(h.keys)[0,:2].T[rows].long()
  key=routes[k]
  ok=(keys[:,0]==key[0])&(keys[:,1]==key[1])
  if not ok.any():return None
  assert int(ok.sum())==1
  row=rows[ok][0]
  P=view(o.assembly.contact_inputs)[0,row]
  ids=P[:4].contiguous().view(torch.int32).long();wt=P[4:8].double()
  st=view(h.state)[0,row];norm=st[4:7].double()
  d=view(h.data)[0].T[row].double()
  y=(trial[ids.clamp_min(0)].double()*wt[:,None]).sum(0)
  H=P[11:17][[0,1,2,1,3,4,2,4,5]].double().view(3,3)
  return ids,wt,norm,trial[ids.clamp_min(0)].double(), [float((d[15]-norm@y)*1e6),float(norm@st[:3].double()),float(norm@P[8:11].double()),float(norm@H@norm),float(view(o.contact.compliance).reshape(-1)[row])]
 from nedo.nn.network import node_features""")
src=src[:src.index('  with open(dest/')] + """
  with open(dest/f'track_{weight}.csv','w') as f:
   wr=csv.writer(f);wr.writerow('frame j k0 k1 p_in L_in F_in K C sx sy sz move predL p_out L_out'.split())
   switches=torch.tensor([[dr if first<=j<=last else 0,sc if first<=j<=last else 0] for j in range(16)],device='cuda',dtype=torch.bool)
   for k,key in routes.items():
    reset(k)
    prev=track(k)
    for j in range(1,16):
     flags.copy_(switches[j]);graph.replay()
     assert state.result[0] and not diag.any() and not status[0,2]
     cur=track(k)
     if prev is not None:
      ids,wt,norm,x0,beg=prev
      move=float(norm@((trial[ids.clamp_min(0)].double()-x0)*wt[:,None]).sum(0))
      end=cur[-1][:2] if cur is not None else [None,None]
      wr.writerow([k,j,*key,*beg,*(state.hist.log_scale.exp()*1.e6).flatten().tolist(),move*1e6,max(0.,beg[2]-beg[3]*move),*end])
     prev=cur
  print(weight,flush=True)
"""+src[src.index('if __name__'):]
exec(compile(src,__file__,'exec'))
