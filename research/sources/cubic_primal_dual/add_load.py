from pathlib import Path
base=Path(__file__).resolve().parent
s=Path('cold.py').read_text()
s=s.replace('  vals=torch.stack([*metrics(b),*metrics(a),(b-check).norm()/n**.5]).tolist()', '''  hi=torch.where(wt!=0,ids,-1).amax(1)
  pick=(hi>=n)&(hi<n+2562)&active.any(1)
  normal=view(h.state)[0,rows,4:7].double()
  data=view(h.data)[0].T[rows].double()
  d=(trial[ids.clamp_min(0)].double()*wt[:,:,None]).sum(1)
  depth=data[:,15]-(d*normal).sum(1)
  load=(lam*normal).sum(1).clamp_min(0.)
  presolve=(pkt[:,8:11].double()*normal).sum(1).clamp_min(0.)
  slip=d-data[:,:3]
  v=(slip-normal*(normal*slip).sum(1,keepdim=True)).norm(dim=1)*300
  vals=torch.stack([*metrics(b),*metrics(a),(b-check).norm()/n**.5,load[pick].sum(),presolve[pick].sum(),(v*load)[pick].sum(),depth[pick].clamp_min(0.).max() if pick.any() else depth.new_zeros(()),depth.clamp_min(0.).max() if len(depth) else depth.new_zeros(())]).tolist()''')
s=s.replace("rms_check_N'.split()", "rms_check_N load_N prediction_N load_slip_W depth_m depth_all_m'.split()").replace("float('nan')]*7","float('nan')]*12").replace("f'cold_{tag}.csv'","f'loads_{tag}.csv'").replace("f'train/weights_{tag}.pt'", "('../official_fb/train/weights_500000.pt' if not tag.isdigit() else f'train/weights_{tag}.pt')").replace("   wr.writerow(stats(k,0))", "   wr.writerow(stats(k,0))").replace("    graph.replay();row=", "    graph.replay()\n    if j not in (1,5,15):continue\n    row=")
s='''import sys
from pathlib import Path
if sys.argv[1]=='old':
 here=Path(__file__).resolve().parent
 sys.path[:]=[s for s in sys.path if Path(s).resolve()!=here]
 sys.path.insert(0,str(here.parent/'official_fb'))
'''+s
for name in ['cubic_primal_dual','cubic_pd_fb_embedded','cubic_pd_prox_embedded','cubic_pd_direct_embedded']:
 (base.parent/name/'loads.py').write_text(s)
