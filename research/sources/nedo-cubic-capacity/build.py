from pathlib import Path
import shutil,os
src=Path(os.environ['O'])/'nedo'
root=Path('hard_src/nedo')
shutil.copytree(src,root,dirs_exist_ok=True,ignore=shutil.ignore_patterns('__pycache__'))
shutil.copyfile('hard_ops.py',root/'hard_ops.py')
def patch(name,old,new,number=1):
 p=root/name
 s=p.read_text()
 assert s.count(old)==number,(name,old,s.count(old))
 p.write_text(s.replace(old,new))
p=root/'energy/contact.py'
s=p.read_text()
patch('energy/contact.py',s[s.index('    penetration ='):s.index('\n\n@wp.func\ndef friction_work')],Path('hard_contact.inc').read_text())
b='train/batch.py'
patch(b,'from ..state import BodyContact','from ..hard_ops import initialize_group,limit\nfrom ..state import BodyContact')
patch(b,'        reference = target.clone()', '        target = initialize_group(group,contacts,target)\n        reference = target.clone()')
patch(b,'        after, proposal_grad = energy.total_and_gradient(proposal, inertial, current)\n        bucket.backward(proposal_grad,', '''        proposal, gain = limit(group, sizes, candidate, proposal)
        after, proposal_grad = energy.total_and_gradient(proposal, inertial, current)
        bucket.backward(proposal_grad*gain,''')
patch(b,'        after, proposal_grad = energy.total_energy(proposal, node_ids, inertial, current)', '''        trial, gain = limit(group, sizes, candidate, proposal)
        proposal = trial + (proposal - proposal.detach())*gain
        after, proposal_grad = energy.total_energy(proposal, node_ids, inertial, current)''')
patch('train/runner.py','    if config.solver.dat:\n        raise ValueError("DAT is only supported for inference")','    assert config.solver.dat, "hard contact requires DAT"')
s='solver/solver.py'
patch(s,'        state.iteration = 0\n        if state.history is None:', '''        from ..hard_ops import separate
        state.candidate = separate(state.candidate,state.body_contact,0.25*self.model.config.body_contact_radius)
        state.collision_snapshot = self.detect(state.candidate)
        state.iteration = 0
        if state.history is None:''')
patch(s,'        proposal = self._truncate(state, self.constrain(current + update[0], control))','''        from ..hard_ops import bound
        proposal = self._truncate(state,bound(current,self.constrain(current+update[0],control),state.body_contact))''')
# Use the same feasible set on the graph path. Refresh the pairs after
# repairing a predictor supplied across a moving body boundary.
patch('solver/graph.py','        self.condition.copy_(1 - self.status[_REFRESH:_REFRESH + 1])\n        self.prepare_pending.zero_()', '''        from ..hard_ops import separate
        state.candidate.copy_(separate(state.candidate,self.body,0.25*solver.model.config.body_contact_radius))
        self.refresh()
        self.condition.copy_(1 - self.status[_REFRESH:_REFRESH + 1])
        self.prepare_pending.zero_()''')
patch('solver/graph.py','        proposal = solver.constrain(current + update[0], control)','''        from ..hard_ops import bound
        proposal = bound(current,solver.constrain(current + update[0], control),self.body)''')
patch('train/pool.py','            state.collision_snapshot = solver.detect(state.inertial)','''            from ..hard_ops import initialize_group
            contacts=[state.body_contact]
            reference=initialize_group([episode],contacts,state.inertial[None])[0]
            state.body_contact=contacts[0]
            state.collision_snapshot = solver.detect(reference)''')
patch(b,'from ..hard_ops import initialize_group,limit','from ..hard_ops import initialize_group\nfrom ..collision.batch_dat import limit')
exec(Path('generate_dat.py').read_text(),{})
