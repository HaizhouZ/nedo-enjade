from pathlib import Path
root=Path(__file__).resolve().parents[1]
src=(root/'pcg_cold.py').read_text()
src=src[:src.index(" with open(dest/")]+"""
 for k in range(605,665,10):
  reset(k)
  for _ in range(6):graph.replay()
  assert not status[0,2].item() and not diag.any().item()
 ev=[torch.cuda.Event(enable_timing=True) for _ in range(7)]
 with open(root/'speed'/f'budget_{tag}.csv','w') as f:
  wr=csv.writer(f);wr.writerow('frame j ms R'.split())
  for i,k in enumerate(range(605,1201,10)):
   reset(k)
   np.testing.assert_allclose(trial[:n].cpu().numpy(),old['initial'][i],rtol=0,atol=2e-7)
   ev[0].record()
   for j in range(1,7):graph.replay();ev[j].record()
   ev[-1].synchronize()
   reset(k)
   for j in range(1,7):
    graph.replay();row=stats(k,j)
    assert np.isfinite(row[5])
    wr.writerow([k,j,ev[0].elapsed_time(ev[j]),row[5]*1000])
"""+src[src.index('if __name__'):]
exec(compile(src,__file__,'exec'))
