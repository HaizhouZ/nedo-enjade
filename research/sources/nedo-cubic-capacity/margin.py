from pathlib import Path
import shutil
root=Path('margin_src/nedo')
shutil.copytree('order_src/nedo',root,dirs_exist_ok=True,ignore=shutil.ignore_patterns('__pycache__'))
for file in ['solver/graph.py','solver/solver.py']:
 p=root/file
 s=p.read_text().replace('from ..hard_ops import bound','from ..hard_ops import bound,separate')
 s=s.replace('bound(state.positions,target,self.body)','separate(target,self.body,0.0005)').replace('bound(self.state.candidate,self.pred_target,self.body)','separate(self.pred_target,self.body,0.0005)').replace('target=bound(state.positions,target,state.body_contact)','target=separate(target,state.body_contact,0.0005)')
 p.write_text(s)
Path('margin_rollout.py').write_text(Path('order_rollout.py').read_text().replace('order_src','margin_src'))
