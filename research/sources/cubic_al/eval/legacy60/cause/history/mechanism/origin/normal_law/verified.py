from pathlib import Path
exec(Path(__file__).with_name('pcg_check.py').read_text().split("exec(compile")[0])
src=src.replace(' from training.enjade_matrix import apply_cloth_matrix',''' from training.enjade_matrix import _compiled,cloth_matrix_views
 views=cloth_matrix_views(o.pcg.assembly)
 rows0,meta0,coeff0,inv0=views
 enabled=torch.ones(1,device="cuda",dtype=torch.int32)
 def apply_cloth_matrix(assembly,d):
  vector=torch.zeros_like(trial); vector[:n].copy_(d)
  output=torch.empty_like(d)
  _compiled(d.device,meta0.shape[1],inv0.shape[1])(rows0,meta0,coeff0,inv0,vector.flatten(),output.flatten(),enabled,3*n)
  return output''')
src=src.replace('  pc,res=metrics(b,dp)','''  if k==605 and j==3:
   col=meta0[:int(rows0[4*n]),0]
   print(n,len(trial),col.min().item(),col.max().item(),int((col>=n).sum()),flush=True)
  pc,res=metrics(b,dp)''')
src=src.replace('  pcgres=view','  assert torch.isfinite(nn).all(),(k,j,nn)\n  pcgres=view')
src=src.replace('pcg_check.csv','verified.csv')
exec(compile(src,__file__,'exec'))
