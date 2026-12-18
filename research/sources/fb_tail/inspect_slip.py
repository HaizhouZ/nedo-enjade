from evaluate import *
from sphere import z,q,v,x,n,zup,body
from enjade import SimulationCfg
import time
out=Path('../long_fb')
zz=np.load(out/'full.npz')
for key in ['x','b','f']:assert np.array_equal(z[key],zz[key])
bodies=zup(zz['body'])
np.testing.assert_allclose(body,bodies[:len(body)],atol=1e-7)
@torch.no_grad()
def main():
 tag=sys.argv[1];outer,inner,count=map(int,sys.argv[2:5])
 fbmode=tag.startswith('fb')
 cfg=SimulationCfg(dt=1/300,sweeps=1 if fbmode else outer)
 cfg.solver.inner=inner;cfg.solver.linesearch=not fbmode and not tag.startswith('no');cfg.solver.hybrid_dat_coordinates='auto'
 probe=Probe(clip,300,p.margin,gap=p.gap,fb_width=p.fb_width,material=ShellMaterial(thickness=th,young=E,density=400.,bending_modulus=D),stiffness=p.stiffness,friction=p.friction,check_assembly=False,hybrid_dat='auto',cold_reseed=False,quadratic=False,solver_cfg=cfg)
 sim,w,o=probe.sim,probe.world,probe.owner
 w.set_kinematics(q,v);w.set_targets(np.concatenate([x,bodies[1]]))
 pos,vel,tar,status,diag=[torch.from_dlpack(y) for y in (w.position_data,w.velocity,w.target,o.integration.status,o.assembly.data.diagnostic)]
 targets=torch.tensor(bodies,device='cuda')
 from enjade.common.fields import Field
 h=o.contact.history
 for t in (h.rows,h.previous,h.state,h.data,o.assembly.contact_inputs,o.integration.trial,o.integration.anchor,o.integration.scalars,status):
  a=t if isinstance(t,torch.Tensor) else torch.from_dlpack(t)
  print(a.shape,a.stride(),a.dtype)
 print('mass',o.integration.integers[0,Field.particle_mass].item(),o.final_accept)
 print('mapping',np.max(abs(torch.from_dlpack(o.integration.positions).reshape(-1,3).cpu().numpy()-q)))
 print('capacity',len(bodies[0]),zz['b'][:2])
if __name__=='__main__':
 stream=torch.cuda.Stream()
 with torch.cuda.stream(stream),gpu.stream(gpu.Stream(handle=stream.cuda_stream)):main()
