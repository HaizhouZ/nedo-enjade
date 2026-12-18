from pathlib import Path
import os
src=(Path(__file__).resolve().parent.parent/'embed.py').read_text()
src=src[:src.index("  def metrics(f)")] + """
  norm=view(h.state)[0,rows,4:7].double()
  H=pkt[:,11:17][:,[0,1,2,1,3,4,2,4,5]].double().view(-1,3,3)
  kn=((H@norm[...,None]).squeeze(-1)*norm).sum(1)
  L=(lam*norm).sum(1).clamp_min(0.)
  F=(pkt[:,8:11].double()*norm).sum(1)
  act=kn>1.e-4
  def rms(t):return t.norm()/n**.5*1000
  assert rms(b-check)<.002+1.e-5*rms(b)
  key=view(h.keys)[0,:2].T[rows].long()
  hi=torch.where(wt!=0,ids,-1).amax(1)
  data=view(h.data)[0].T[rows].double()
  p=data[:,15]-((trial[ids.clamp_min(0)].double()*wt[:,:,None]).sum(1)*norm).sum(1)
  c=view(o.contact.compliance).reshape(-1)[rows].double()
  z=L.argmax()
  q=key[z]
  top=a.square().sum(1)
  vals=torch.stack([rms(a),rms(b),act.sum(),kn[act].square().mean().sqrt(),kn.max(),L[z],F[z],p[z]*1e6,kn[z],c[z],p.max()*1e6,state.hist.log_scale.exp().flatten()[0]*1e6,top.max()/top.sum(),top.argmax().double(),q[0].double(),q[1].double(),hi[z].double()]).tolist()
  return [k,j,*vals]
"""+src[src.index(' reset(605);step();step()'):src.index(" with open(dest/")]+"""
 law=Path.cwd().name
 for weight in ['cubic_al_control_fb','cubic_al_embedded','cubic_al_embedded_high']:
  ck=torch.load(f'../{weight}/train/weights_500000.pt',map_location='cpu',weights_only=True)['network']
  net.load_state_dict(ck)
  assert all(torch.equal(v.cpu(),ck[k]) for k,v in net.state_dict().items())
  with open(dest/f'{law}__{weight}.csv','w',buffering=1) as f:
   wr=csv.writer(f);wr.writerow('frame j R rhs active K Kmax L F p Klocal C pmax scale top1 id k0 k1 hi'.split())
   for i,k in enumerate(range(605,1201,10)):
    reset(k)
    np.testing.assert_allclose(trial[:n].cpu().numpy(),old['initial'][i],rtol=0,atol=2e-7)
    for j in range(16):
     if j:graph.replay()
     if status[0,2].item() or diag.any().item() or (j and not state.result[0].item()):break
     if j in [0,1,3,5,10,15] or k in [745,805,825,845,855,1075,1095,1195]:wr.writerow(stats(k,j))
   print(law,weight,flush=True)
"""+src[src.index('if __name__'):]
exec(compile(src,__file__,'exec'))
