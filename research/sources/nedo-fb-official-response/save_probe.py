from pathlib import Path
import os
root=Path(os.environ['OUT'])
s=(root/'original805.py').read_text()
s=s.replace('    f,_=node_features', '''    if j>=11:
     torch.save(dict(g=g.cpu(),last=last.cpu(),dx=dx.cpu(),log_scale=h.log_scale.cpu(),pinned=state.mask.cpu(),edges=state.edges.cpu()),Path(os.environ['OUT'])/'data'/f'obs_{j}.pt')
    f,_=node_features''')
s=s.replace("dest/'history805.csv'","dest/'replay805.csv'")
exec(compile(s,'save_probe.py','exec'))
