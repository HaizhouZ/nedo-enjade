from pathlib import Path
exec(Path(__file__).with_name('line.py').read_text().rsplit('exec(compile',1)[0])
src=src[:src.index("  pc,res=metrics(b,dp)")]+"""  res=view(o.pcg.workspace.residual).reshape(-1,3)[:n].double().clone()
  ad=b.double()-res
  u=dp.double()
  bd=(b*u).sum(); cv=(ad*u).sum()
  pc=torch.stack([bd,cv,cv/bd,res.norm()/b.norm(),bd-.5*cv,u.norm()/n**.5*1e6,(-res[:,2]*u[:,2]).sum(),(b[:,2]*u[:,2]).sum()])
  check=abs(pc[2]-1)
  nn=torch.zeros_like(pc)
"""+src[src.index("  def row(tag"):]
src=src.replace("return [a,b]","return [a]").replace("pcg_line.csv","pcg_native.csv")
exec(compile(src,__file__,'exec'))
