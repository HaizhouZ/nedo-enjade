"""Counterfactual comparison of controller outputs on the same round-8 FB input."""
from pathlib import Path
s=Path('diagnose/replay.py').read_text()
s=s.replace("other.load_state_dict(torch.load('run/weights_200000.pt',map_location='cpu',weights_only=True)['network'])","""other.load_state_dict(torch.load(Path(os.environ['O'])/('checkpoints/2026-12-'+arm[-2:]+'.pt'),map_location='cpu',weights_only=True)['network'])""")
s=s.replace("arm=='swap_scale'", "arm.startswith('swap_scale')").replace("arm=='swap_both'", "arm.startswith('swap_both')").replace("arm=='swap_direction'", "arm.startswith('swap_direction')")
s=s.replace("    elif name=='check':","""    elif name=='split':
        cases=[('new',250000,True,True,arm+ck,8,True) for rep in range(3) for ck in ['05','08'] for arm in ['swap_scale','swap_direction','swap_both']]
    elif name=='check':""")
exec(compile(s,'replay_split','exec'))
