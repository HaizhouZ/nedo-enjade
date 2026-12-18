from pathlib import Path
exec(Path(__file__).with_name('pcg_check.py').read_text().split("exec(compile")[0])
src=src.replace('cfg.solver.linesearch=pcg','cfg.solver.linesearch=True').replace(' w,o=probe.world,probe.owner',' w,o=probe.world,probe.owner\n line=o.linesearch;assert line is not None\n o.linesearch=None')
src=src.replace('  advance()\n  a=row','''  line()
  dq=view(o.pcg.soft_result).reshape(-1,3)[:n].clone()
  alpha=(dp.double()*dq).sum()/dp.double().square().sum()
  assert (dq-alpha*dp).norm()<1e-5*dp.norm()
  bd,cv=pc[0]*alpha,pc[1]*alpha**2
  pc=torch.stack([bd,cv,pc[2]*alpha,((1-alpha)*b.double()+alpha*res).norm()/b.double().norm(),bd-.5*cv,pc[5]*alpha,alpha**2*(pc[6]+pc[7])-alpha*pc[7],pc[7]*alpha])
  advance()
  dp=dq
  a=row''').replace("'pcg_check.csv'","'pcg_line.csv'")
exec(compile(src,__file__,'exec'))
