from pathlib import Path
exec(Path('verified.py').read_text().rsplit('exec(compile',1)[0])
src=src.replace('cfg.solver.linesearch=pcg','cfg.solver.linesearch=True').replace(' w,o=probe.world,probe.owner',' w,o=probe.world,probe.owner\n line=o.linesearch;assert line is not None\n o.linesearch=None')
src=src.replace('  advance()\n  a=row',"""  # Fork before native nonlinear transition, measuring line-searched and unscaled variants.
  line()
  dq=view(o.pcg.soft_result).reshape(-1,3)[:n].clone()
  alpha=(dp.double()*dq).sum()/dp.double().square().sum()
  assert (dq-alpha*dp).norm()<1e-5*dp.norm()
  bd,cv=pc[0]*alpha,pc[1]*alpha**2
  qt=torch.stack([bd,cv,pc[2]*alpha,((1-alpha)*b.double()+alpha*res).norm()/b.double().norm(),bd-.5*cv,pc[5]*alpha,alpha**2*(pc[6]+pc[7])-alpha*pc[7],pc[7]*alpha])
  advance()
  line_row=row('pcg_line',dq,qt)
  transfer(True)
  native_solve()
  dp2=view(o.pcg.soft_result).reshape(-1,3)[:n].clone()
  pc2,_=metrics(b,dp2)
  assert torch.isfinite(pc2).all()
  assert (dp2-dp).norm() < 1.e-3*dp.norm()
  dp=dp2;pc=pc2
  advance()
  a=row""").replace('return [a,b]','return [a,b,line_row]').replace('verified.csv','paired_pcg.csv')
Path('compare_pcg.py').write_text(src)
