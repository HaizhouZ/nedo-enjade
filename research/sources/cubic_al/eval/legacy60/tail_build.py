from pathlib import Path
body="""
  normal=view(h.state)[0,rows,4:7].double()
  normal_load=(normal*lam).sum(1)
  nf=normal*normal_load[:,None]
  hi=torch.where(wt!=0,ids,-1).amax(1)
  masks=(hi<n,(hi>=n)&(hi<n+2562),hi>=n+2562)
  parts=[-free.r[:n].double()]
  for mask in masks:
   for f in (nf,lam-nf):
    parts.append(calc(mask[:,None]*f)-parts[0])
  assert (sum(parts)-a).norm()<1e-7
  r2=a.square().sum()
  def frac(y):return (a*y).sum()/r2
  top=a.square().sum(1).topk(10)
  vals=torch.stack([a.norm()/n**.5*1000,b.norm()/n**.5*1000,top.values[0]/r2,top.values.sum()/r2,top.indices[0].double(),*map(frac,parts),normal_load.max(),state.hist.log_scale.exp().flatten()[0]*1e6,*[v.norm()/n**.5*1000 for v in parts]]).tolist()
  return [k,j,*vals]
"""
for which in ['old','embed']:
 s=Path(which+'.py').read_text()
 s=s[:s.index('  def metrics(f)')]+body+s[s.index(' reset(605);step();step()'):]
 s=s.replace('range(1,51)','range(1,16)').replace('frame outer rms_N net_N abs_torque_Nm applied_rms_N applied_net_N applied_abs_torque_Nm rms_check_N','frame j R rhs top1 top10 id bulk cloth_n cloth_t ball_n ball_t floor_n floor_t maxFn scale_um B Cn Ct Sn St Gn Gt')
 start=s.index(' with open(dest/')
 s=s[:start]+""" for weights in ('official_fb','cubic_al_control_fb'):
  ck=torch.load(f'../{weights}/train/weights_500000.pt',map_location='cpu',weights_only=True)['network']
  net.load_state_dict(ck)
  assert all(torch.equal(t.cpu(),ck[key]) for key,t in net.state_dict().items())
  with open(dest/f'tail_"""+which+"""_{weights}.csv','w') as file:
"""+''.join(' '+l for l in s[s.index('  wr=csv.writer'):s.index('if __name__')].splitlines(keepends=True))+s[s.index('if __name__'):]
 Path('tail_'+which+'.py').write_text(s)
