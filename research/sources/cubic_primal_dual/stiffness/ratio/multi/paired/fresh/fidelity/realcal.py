from common import *
# Generate fresh calibration snapshots using the upstream simulation, separate from the test frames.
from nedo.state import State
key=sys.argv[2];dest=make(key)
w.network=net('05');w._fused_cache=None;w.iteration_graph=None
scene_state=State(scene.positions.clone(),scene.velocity.clone())
for k in range(10,601,20):
 while scene_state.frame<k:
  j=scene_state.frame
  w.step_many(scene_state,[ctl(i) for i in range(j,min(j+10,k))],compute_last_energy=False)
  assert scene_state.frame>j
 st=State(scene_state.positions.clone(),scene_state.velocity.clone(),scene_state.previous_velocity.clone(),scene_state.history.clone(),frame=k)
 torch.save(st,dest/f'start{k}.bin')
 print(k)
