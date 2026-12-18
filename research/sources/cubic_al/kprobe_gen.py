from pathlib import Path
s=Path('cold.py').read_text()
s=s[:s.index(' def stats(')]+''' from enjade.common.fields import Field
 I=view(o.integration.integers)[0]
 def obs():
  rows=view(h.rows)[0,:int(status[0,1])].long();rows=rows[rows>=0]
  pkt=view(o.assembly.contact_inputs)[0,rows]
  norm=view(h.state)[0,rows,4:7].double()
  H=pkt[:,11:17][:,[0,1,2,1,3,4,2,4,5]].double().view(-1,3,3)
  kn=((H@norm[...,None]).squeeze(-1)*norm).sum(1)
  fn=(pkt[:,8:11].double()*norm).sum(1).clamp_min(0)
  a=kn>1.e-4
  return torch.stack([a.sum(),(kn.square().sum()/a.sum().clamp_min(1)).sqrt(),fn[a].mean(),kn.max()])
 levels=list(map(float,os.environ.get('LEVELS','500000').split(',')))
 def change(a):
  if hasattr(Field,'al_a'):I[Field.al_a].view(torch.float32).fill_(a)
 change(levels[0])
 reset(605);step();step()
 graph=torch.cuda.CUDAGraph()
 with gpu._suspend_capture_gc(),torch.cuda.graph(graph,stream=torch.cuda.current_stream()):step()
 with open(dest/f'k_{tag}.csv','w',buffering=1) as f:
  wr=csv.writer(f);wr.writerow('a frame j n k f maxK'.split())
  for a in levels:
   change(a)
   for k in range(605,1200,20):
    reset(k)
    for j in range(16):
     if j:graph.replay()
     if status[0,2].item() or diag.any().item() or (j and not state.result[0].item()):break
     if j in (0,1,5,10,15):wr.writerow([a,k,j,*obs().tolist()])
   print('finished',a,flush=True)
''' +s[s.index("if __name__=='__main__'"):]
s=s.replace("f'train/weights_{tag}.pt'", "(f'train/weights_{tag}.pt' if tag!='ref' else '../official_fb/train/weights_500000.pt')")
Path('kprobe.py').write_text(s)
