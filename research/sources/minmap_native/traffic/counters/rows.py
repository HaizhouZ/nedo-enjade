from pathlib import Path
import numpy as np,sys
root=Path(__file__).resolve().parents[2]
s=(root/'pcg_cold.py').read_text().split(' reset(605);step();step()')[0]
s+="""
 reset(605);step();step();torch.cuda.synchronize()
 prior=torch.cuda.CUDAGraph()
 with gpu._suspend_capture_gc(),torch.cuda.graph(prior,stream=torch.cuda.current_stream()):step()
 a=o.pcg.assembly
 print("frame,entries,max_row,p99_row,p50_row,max_warp_length,median_warp_length,slowest_block,slowest_vertex")
 for k in [605,905,1195]:
  reset(k)
  for _ in range(14):prior.replay()
  bd=view(a.bounds).cpu().numpy()//3
  t=view(a.rows).cpu().numpy()[:-1].reshape(-1,4)
  nn=t[:,1]-t[:,0]
  lens=[]
  for l,r in zip(bd[:-1],bd[1:]):
   lens.append(np.pad(nn[l:r].repeat(3),(0,288-3*(r-l))).reshape(9,32).max(1))
  print(k,nn.sum(),nn.max(),np.percentile(nn,99),np.median(nn),np.max(lens),np.median(lens),np.argmax(np.max(lens,axis=1)),nn.argmax(),sep=',')
stream=torch.cuda.Stream()
with torch.cuda.stream(stream),gpu.stream(gpu.Stream(handle=stream.cuda_stream)):run('20')
"""
exec(compile(s,str(root/'pcg_cold.py'),'exec'))
