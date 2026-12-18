from pathlib import Path
base=Path(__file__).resolve().parents[1]
s=(base/'pcg_cold.py').read_text()
s=s[:s.index(' def stats(k,j):')]+"""
 from curvature import Quadratic
 from training.enjade_matrix import apply_cloth_matrix
 from training.enjade_cloth_gradient import ClothGradient
 quad=Quadratic(o,free)
 gradient=ClothGradient([o],energy_diagonal=True)
 torch.manual_seed(317)
 print('n',n,len(trial),free.table.shape,quad.C.shape,quad.rows.shape,flush=True)
 records=[]
 for k in [605,805,935,1095,1195]:
  reset(k)
  for j in range(6):
   if j:step()
   assert not status[0,2].item() and not diag.any().item()
   if j not in (0,2,5):continue
   gradient.force[o]()
   true_diag=view(o.assembly.data.inverse)[:,3:6].view(-1,3,3).diagonal(dim1=-1,dim2=-2)[:n]
   dd=gradient.energy_diagonals[0][:n]
   rel_diag=float((dd-true_diag).norm()/true_diag.norm())
   rr=gradient.outputs[o][:n]
   rel_rhs=float((rr-rhs).norm()/rhs.norm())
   for kind,d in [('random',torch.randn_like(rhs)),('rhs',rhs.clone()),('vertical',torch.tensor([0.,0.,1.],device='cuda').expand_as(rhs).contiguous()),('jacobi',(rhs/dd).contiguous())]:
    full=torch.zeros_like(view(o.assembly.data.rhs).view(-1,3))
    full[:n]=d
    prod=apply_cloth_matrix(o.assembly.data,full)[:n]
    ref=(prod.double()*d).sum().item()
    val=quad(d).item()
    rel=abs(ref-val)/max(1e-16,abs(ref))
    records.append((k,j,kind,ref,val,rel,rel_diag,rel_rhs))
    if k==605 and j==0:print(records[-1],flush=True)
 arr=np.array([x[-3:] for x in records]);print('max relative error q diag rhs',arr.max(0),flush=True)
 with open(base/'ncg/verification.csv','w') as fp:
  wr=csv.writer(fp);wr.writerow('frame j direction assembled local relative diag_error rhs_error'.split());wr.writerows(records)
 assert np.max(arr[:,0])<.001 and np.max(arr[:,1])<1e-4 and np.max(arr[:,2])<1e-3
"""+s[s.index('if __name__'):]
exec(compile(s,__file__,'exec'))
