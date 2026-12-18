"""Evaluate the real gradients on each calibrated policy's own valid trial trajectory.
Use pre-step old-architecture observations and recorded natural-plus-SOC gradients."""
from pathlib import Path
import sys,os
out=Path(os.environ['OUT'])
tag=sys.argv[1]
conf={'baseline':(0,1.),'local6':(6,1.),'local8':(8,1.),'local10':(10,1.),'gentle':(6,1.125),'mild':(6,1.25),'eight_low':(8,1.125),'slight8':(8,1.0625)}[tag]
s=(out/'distribution.py').read_text()
s=s[:s.index('        for K,D,R in [')]+'''        for K,D,R in [(*conf,0.)]:
'''+s[s.index('            install(net,ref,D,D)'):]
s=s.replace("f'{mode}_frozen_states.pt'", "f'{mode}_{source_id}_states.pt'")
s=s.replace("h=History(h0,p,s[:,:1,:]+math.log(D))","h=History(h0,p,s[:,:1,:])")
s=s.replace("'data/aggregate.csv'", "f'data/{tag}_actual.csv'")
source_id='frozen' if tag=='baseline' else 'rms'+tag
exec(compile(s,'own-distribution','exec'))
