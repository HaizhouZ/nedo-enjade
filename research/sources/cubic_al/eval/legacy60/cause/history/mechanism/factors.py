from pathlib import Path
src=(Path(__file__).resolve().parents[3]/'embed.py').read_text()
src=src[:src.index(' def stats(k,j):')]+"""
 import itertools
 law='F' if Path.cwd().name.endswith('control_fb') else 'C'
 from nedo.state import History
 flags=torch.zeros((3,3),device='cuda')
 original=net.forward
 def modified(**kw):
  d,hist=original(**kw)
  return d*flags[0].exp(),History(hist.last_gradient,hist.last_update*flags[1].exp(),hist.log_scale+flags[2])
 net.forward=modified
 reset(605);step();step()
 graph=torch.cuda.CUDAGraph()
 with gpu._suspend_capture_gc(),torch.cuda.graph(graph,stream=torch.cuda.current_stream()):step()
 def read():
  b=rhs.double()
  r=(b.norm()/n**.5)*1000
  g=-(b[:,2]*state.hist.last_update[0,:,2].double()).sum()
  return torch.stack([r,g,state.hist.log_scale.flatten()[2].double().exp()*1e6,
             (trial[:n,2]-start).double().abs().max()*1.e6, state.result[0],status[0,2],diag.any()])
 zeros=flags.clone()
 arms=[(''.join(map(str,bits)),1.5,bits) for bits in itertools.product([0,1],repeat=3)]
 arms.extend([('minus',.98,[1,1,1]),('plus',1.02,[1,1,1]),('repeat',1,[0,0,0]),('big',1.35,[1,1,1])])
 for who in ['F','C']:
  name='cubic_al_embedded' if who=='C' else 'cubic_al_control_fb'
  net.load_state_dict(torch.load(f'../{name}/train/weights_500000.pt',map_location='cpu',weights_only=True)['network'])
  with open(dest/f'factors_{law}{who}.csv','w',buffering=1) as f:
   wr=csv.writer(f);wr.writerow('law net arm frame j rhs gradZ sz maxDz ok status diag'.split())
   for arm,t,bits in arms:
    mask=flags.clone().zero_()
    mask[:,2]=np.log(t)*flags.new_tensor(bits)
    for k in range(605,1201,10):
     reset(k)
     vals=[]
     flags.zero_()
     for j in range(1,16):
      if j==3:
       start=trial[:n,2].clone()
       flags.copy_(mask)
      elif j==4:flags.zero_()
      graph.replay()
      if j in [3,4,5,8,10,15]:vals.append(read())
     for j,row in zip([3,4,5,8,10,15],torch.stack(vals).tolist()):
      wr.writerow([law,who,arm,k,j,*row])
    print(law,who,arm,flush=True)
"""+src[src.index('if __name__'):]
exec(compile(src,__file__,'exec'))
