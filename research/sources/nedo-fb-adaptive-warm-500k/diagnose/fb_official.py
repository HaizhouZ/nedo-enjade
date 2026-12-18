"""Diagnostic transfer through the very same FB solver. No training."""
from pathlib import Path
s=Path('diagnose/replay.py').read_text()
s=s.replace("saved=torch.load((Path('run') if ckpt=='new' else root)/f'weights_{step:06}.pt',map_location='cpu',weights_only=True)","""path=Path(os.environ['O'])/f'checkpoints/2026-12-{ckpt}.pt' if ckpt in ('05','08') else Path('run')/f'weights_{step:06}.pt'
    saved=torch.load(path,map_location='cpu',weights_only=True)""")
s=s.replace("if arm!='base':","if arm not in ('base','history_cap'):")
s=s.replace("        scale=w.hist.log_scale.exp().reshape(3)","""        scale=w.hist.log_scale.exp().reshape(3)
        if arm=='history_cap':
            w.hist.log_scale.clamp_max_(math.log(.5*.85*.02))""")
s=s.replace("    elif name=='check':","""    elif name=='transfer':
        cases=[(ck,s,True,True,mode) for j in range(3) for ck,s in [('new',250000),('05',500000),('08',0),('new',270000)] for mode in ('base','history_cap')]
    elif name=='check':""")
exec(compile(s,'replay_transfer','exec'))
