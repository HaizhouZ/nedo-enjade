from pathlib import Path
p=Path('phase2/fast/fixed_sampler.py')
s=p.read_text().replace('def __init__(self, path, meta):','def __init__(self, path, meta, *, load_history=True):',1)
s=s.replace('            self.rhs = data["rhs_history"]\n            self.rhs_positions = data["rhs_positions"]','''            # Re-randomized physics always starts cold. Live histories are
            # carried by the solver and network, never read from these arrays.
            if load_history:
                self.rhs = data["rhs_history"]
                self.rhs_positions = data["rhs_positions"]''')
s=s.replace('return RecordedClip(path, self.catalog[source][path])','return RecordedClip(path, self.catalog[source][path],load_history=not self.online_physics)')
p.write_text(s)
p=Path('phase2/fast/fb.py')
s=p.read_text().replace('from training.enjade_dual_training import NativeDualTraining','from soc_backend import SOCBackend as NativeDualTraining\nfrom contextlib import nullcontext')
s=s.replace('        self.b=b\n','        self.b=b\n        self.switch=True\n')
s=s.replace('with gpu.concurrent_worlds():','with (gpu.concurrent_worlds() if self.switch else nullcontext()):')
p.write_text(s)
