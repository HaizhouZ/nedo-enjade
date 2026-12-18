"""Run with run.sh. Use the exact paired runner and replace only the branch and readouts."""
from pathlib import Path
import sys
root=Path(__file__).resolve().parent
src=(root.parent/'run.py').read_text()
def patch(start,end,s):
 global src
 a=src.index(start);b=src.index(end,a)
 src=src[:a]+s+src[b:]
patch('mode,arm=',"zz=np.load('full.npz')",'''mode='long' if len(sys.argv)>2 else 'paired'
arm=sys.argv[2] if mode=='long' else 'base'
arms={'base':(1,1,1),'L80':(.8,1,1),'L120':(1.2,1,1),'D80':(.8,1,0),'C80':(.8,0,1),'D120':(1.2,1,0),'C120':(1.2,0,1),'repeat':(1,1,1)}
dest=out/sys.argv[1]
dest.mkdir(exist_ok=False)
(dest/'arms.json').write_text(json.dumps(arms,indent=2))
sys.argv=[sys.argv[0],'500000','15','8',os.getenv('END','1095' if mode=='paired' else '1800')]
''')
src=src.replace("weights=out.parent/", "weights=out.parent.parent/")
patch('  gains=torch.tensor','  s=AcceptedSample','''  params=torch.tensor(list(arms.values()),device='cuda')
  sel=params[list(arms).index(arm)].clone()
  orig=net.encode
  def route(features,graph):
   base_h,base_d=orig(features,graph)
   f=features.clone()
   f[:,6:12].mul_(sel[0])
   new_h,new_d=orig(f,graph)
   return torch.where(sel[2]!=0,new_h,base_h),torch.where(sel[1]!=0,new_d,base_d)
  net.encode=route
''')
patch(" writer.writerow(('frame'",' for k in range(first,count+1):',""" writer.writerow('frame arm j valid rms_N net_N net_z_N residual_Nm inertia_Nm internal_Nm contacts_Nm angle_step_deg omega_change_rad_s dz_um ctrl_log scale step_um load_N tan_N slip_power_Nm_s tangential_Nm sphere_Nm radius_load_Nm abs_tangential_Nm saturated_N ground_Nm active slip_sum'.split())
 mass=op.free.mass[:n].double()
 dt=op.free.dt.double()
 assert (mass>0).all() and abs(dt.item()-1/300)<1e-8
 def branch(k):
  transfer(False)
  x0=op.x[:n].clone();H=op.inputs[3].clone();keys=op.inputs[2].clone()
  old=state.predictors[o].old.double().clone()
  target=op.free.target[:n].double().clone()
  L0=h.log_scale.clone()
  def tz(a,b):return (a[:,0]*b[:,1]-a[:,1]*b[:,0]).sum()
  J=(mass*old[:,:2].square()).sum()
  for ix,name in enumerate(arms):
   transfer(True)
   assert torch.equal(op.x[:n],x0) and torch.equal(H,op.inputs[3]) and torch.equal(keys,op.inputs[2])
   assert all(torch.equal(a,b) for a,b in zip(fields[:3],stash[:3]))
   assert torch.equal(op.free.target[:n].double(),target) and meter.i.item()==(k-1)*outer
   sel.copy_(params[ix])
   meter.data[k-1].zero_()
   vals=[]
   for j in range(1,16):
    g2.replay()
    X=op.x[:n].double()
    inertia=mass*(X-target)/dt.square()
    r=op.rhs[:n].double()
    bulk=op.free.r[:n].double()
    angle=tz(old,mass*(X-old))/J
    m=meter.data[k-1,j-1,0]
    vals.append(torch.stack([valid.float(),r.square().sum(1).mean().sqrt(),r.sum(0).norm(),r[:,2].sum(),
        tz(X,r),tz(X,inertia),tz(X,inertia-bulk),tz(X,r+bulk),angle*(180/np.pi),tz(old,mass*(X-target))/J/dt[0],(X[:,2]-x0[:,2]).mean()*1e6,
        (h.log_scale-L0).norm(),h.log_scale.exp().mean(),h.last_update.square().sum(-1).mean().sqrt()*1e6,
        m[1],m[2],m[5],m[7],m[8],m[16],m[13],m[12],meter.data[k-1,j-1,1,8],m[0],m[3]]))
   for j,row in enumerate(torch.stack(vals).cpu().tolist(),1):writer.writerow([k,name,j,*row])
  fp.flush()
  transfer(True)
  meter.data[k-1].zero_()
  sel.copy_(params[0])
  print('matched',k,flush=True)
""")
if len(sys.argv)>2:
 patch(" op=state.local.contacts[o]\n assert not op.p", " for k in range(first,count+1):", """ op=state.local.contacts[o]
 mass=op.free.mass[:n].double()
 dt=op.free.dt.double()
 series=[]
 def collect():
  X=op.x[:n].double()
  old=state.predictors[o].old.double()
  inertia=mass*(X-op.free.target[:n].double())/dt.square()
  r=op.rhs[:n].double()
  def tz(v):return (X[:,0]*v[:,1]-X[:,1]*v[:,0]).sum()
  return torch.stack([tz(r),tz(inertia),tz(inertia-op.free.r[:n]),tz(r+op.free.r[:n]),r[:,2].sum(),meter.data[k-1,14,1,8]])
""")
 src=src.replace('   g3.replay()','   series.append(collect())\n   g3.replay()')
 src=src.replace(" if mode==\"paired\" and not error:", " np.savetxt(dest/'balance.csv',torch.stack(series).cpu().numpy(),delimiter=',',header='residual_Nm,inertia_Nm,internal_Nm,contacts_Nm,net_z_N,ground_Nm',comments='')\n if mode==\"paired\" and not error:")
exec(compile(src,'<paired-torque>','exec'))
