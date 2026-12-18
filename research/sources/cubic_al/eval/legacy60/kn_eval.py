from pathlib import Path
src=Path(__file__).with_name('embed.py').read_text()
s=src[:src.index('  def metrics(f)')]+"""
  norm=view(h.state)[0,rows,4:7].double()
  H=pkt[:,11:17][:,[0,1,2,1,3,4,2,4,5]].double().view(-1,3,3)
  kn=((H@norm[...,None]).squeeze(-1)*norm).sum(1)
  fn=(pkt[:,8:11].double()*norm).sum(1)
  act=kn>1.e-4
  assert act.any()
  def rms(t):return t.norm()/n**.5*1000
  assert rms(b-check)<.002+1.e-5*rms(b)
  vals=torch.stack([rms(a),rms(b),act.sum(),kn[act].square().mean().sqrt(),kn[act].median(),kn[act].quantile(.9),kn.max(),fn[act].mean(),kn.norm()/n**.5]).tolist()
  return [k,j,*vals]
"""+src[src.index(' reset(605);step();step()'):src.index(" with open(dest/")]+"""
 from enjade.common.fields import Field
 isal=hasattr(Field,'al_a')
 value=view(o.integration.integers)[0,Field.al_a if isal else Field.fb_inverse].view(torch.float32)
 print('initial',value.item(),flush=True)
 assert abs(value.item()-(16000000 if isal else 0.01))<1.e-6
 levels=[float(l) for l in os.environ['LEVELS'].split(',')]
 with open(dest/('kn_'+os.environ['LABEL']+'.csv'),'w',buffering=1) as file:
  wr=csv.writer(file);wr.writerow('level frame j R rhs active K median p90 maxK fn allK'.split())
  for level in levels:
   value.fill_(level if isal else 1./level)
   for i,k in enumerate(range(605,1201,10)):
    reset(k)
    assert abs(value.item()/(level if isal else 1./level)-1)<1e-6
    np.testing.assert_allclose(trial[:n].cpu().numpy(),old['initial'][i],rtol=0,atol=2e-7)
    for j in range(int(os.environ.get('LAST','15'))+1):
     if j:graph.replay()
     if status[0,2].item() or diag.any().item() or (j and not state.result[0].item()):break
     if j in (0,1,3,5,10,15,30,50):wr.writerow([level,*stats(k,j)])
   print('done',level,flush=True)
"""+src[src.index('if __name__'):]
exec(compile(s,__file__,'exec'))
