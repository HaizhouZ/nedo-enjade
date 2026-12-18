from pathlib import Path
src=(Path(__file__).resolve().parents[3]/'embed.py').read_text()
src=src[:src.index(' def stats(k,j):')]+"""
 import itertools
 law='F' if Path.cwd().name.endswith('control_fb') else 'C'
 from nedo.state import History
 # Bits = trial, multiplier recovery, last_update, log_scale
 flags=torch.zeros((4,3),device='cuda')
 actual=torch.empty((1,n,3),device='cuda')
 original=net.forward
 def modified(**kw):
  d,hist=original(**kw)
  actual.copy_(d*flags[0].exp())
  return actual,History(hist.last_gradient,hist.last_update*flags[2].exp(),hist.log_scale+flags[3])
 net.forward=modified
 be=state.backend
 assert be.soft_steps[0].data_ptr()!=be.solver_steps[0].data_ptr()
 def load(delta,eligible):
  torch._foreach_copy_(be.enabled,list(eligible.unbind(0)))
  torch._foreach_copy_(be.soft_steps,list(delta.unbind(0)))
  torch._foreach_copy_(be.solver_steps,list((delta*(flags[1]-flags[0]).exp()).unbind(0)))
 be.load_proposal=load
 def read():
  free.force_only()
  rows=view(h.rows)[0,:int(status[0,1])].long();rows=rows[rows>=0]
  pkt=view(o.assembly.contact_inputs)[0,rows]
  ids=pkt[:,:4].contiguous().view(torch.int32).long();wt=pkt[:,4:8].double()
  st=view(h.state)[0,rows].double()
  lam=st[:,:3];nf=st[:,4:7];f=pkt[:,8:11].double()
  active=(ids>=0)&(ids<n)&(wt!=0)
  def scatter(force):
   return torch.zeros_like(rhs,dtype=torch.float64).index_add_(0,ids[active],(wt[:,:,None]*force[:,None])[active])
  bulk=-free.r[:n].double()
  a=bulk+scatter(lam);b=rhs.double()
  check=bulk+scatter(f)
  rms=lambda x:x.norm()/n**.5*1000
  d=actual[0,:,2].double()
  data=view(h.data)[0].T[rows].double()
  p=data[:,15]-((trial[ids.clamp_min(0)].double()*wt[:,:,None]).sum(1)*nf).sum(1)
  L=(lam*nf).sum(1)
  F=(f*nf).sum(1)
  v=-(b[:,2]*d)
  contact=-scatter(nf*F[:,None])[:,2].dot(d)
  deep=p>.001
  vdeep=-scatter(nf*(F*deep)[:,None])[:,2].dot(d)
  return torch.stack([rms(a),rms(b),rms(b-check),v.sum(),-a[:,2].dot(d),-bulk[:,2].dot(d),contact,vdeep,deep.sum(),L.max(),p.max()*1e6,state.hist.log_scale.flatten()[2].double().exp()*1e6,d.abs().max()*1.e6, (a.square().sum(1).max()/a.square().sum()),state.result[0],status[0,2],diag.any()])
 reset(605);step();step()
 graph=torch.cuda.CUDAGraph()
 with gpu._suspend_capture_gc(),torch.cuda.graph(graph,stream=torch.cuda.current_stream()):step()
 arms=['0000','1111','0011','1100','0001','1110','1000','0100','1011','0111','0010','1101','1001','0101','1010','0110']
 for who in [law, 'C' if law=='F' else 'F']:
  name='cubic_al_embedded' if who=='C' else 'cubic_al_control_fb'
  net.load_state_dict(torch.load(f'../{name}/train/weights_500000.pt',map_location='cpu',weights_only=True)['network'])
  with open(dest/f'causal_{law}{who}.csv','w',buffering=1) as f:
   wr=csv.writer(f);wr.writerow('law net arm frame j R rhs error g gL bulk normal deep nDeep Lmax pmax sz maxDz top1 ok status diag'.split())
   for arm in ((arms+['repeat','minus','plus']) if who==law else arms[:4]):
    t={'minus':.98,'plus':1.02,'repeat':1.}.get(arm,1.5)
    bits=list(map(int,arm if arm.isnumeric() else '1111'))
    mask=flags.clone().zero_()
    mask[:,2]=np.log(t)*flags.new_tensor(bits)
    for k in range(605,1201,10):
     reset(k)
     flags.zero_()
     for j in range(1,16):
      if j==3:flags.copy_(mask)
      elif j==4:flags.zero_()
      graph.replay()
      if j in ([3,5,10,15] if arm in ['0000','1111','0011','1100'] else [3,15]):
       row=read().tolist()
       wr.writerow([law,who,arm,k,j,*row])
       assert row[-3:]==[1.,0.,0.] and row[2]<.005+1.e-4*row[1],(j,row)
    print(law,who,arm,flush=True)
"""+src[src.index('if __name__'):]
exec(compile(src,__file__,'exec'))
