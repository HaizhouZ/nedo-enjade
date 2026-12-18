"""Write old-model observations and exact frozen-Q+post-SOC seeds on a fixed sequence."""
from pathlib import Path
import os
out=Path(os.environ['OUT'])
src=(out/'calibration.py').read_text()
src=src.replace('    state.search=NativeSearch(o,probe)','''    from training.enjade_matrix import apply_cloth_matrix_views
    class Measure(NativeSearch):
        def __call__(self,full):
            b=state.force()[0].clone()
            d=super().__call__(full)
            self.linear=apply_cloth_matrix_views(self.views,d[0],(self.diag==0).all().int().view(1))[:n]-b
            return d
    state.search=Measure(o,probe)''')
src=src.replace('    def step():','''    packet=torch.empty((n,15),device='cuda')
    def step():
        packet[:,:3].copy_(-state.force()[0])
        packet[:,3:6].copy_(state.hist.last_gradient[0])
        packet[:,6:9].copy_(state.hist.last_update[0])
        packet[:,9:12].copy_(state.hist.log_scale[0])''')
src=src.replace('        alpha=state.search.stats[0,0]', '''        packet[:,12:].copy_(state.search.linear+op.g[:n])
        alpha=state.search.stats[0,0]''')
src=src.replace('    rows=[]','''    packets=[];coords=[]
    rows=[]''').replace('                if not v[0]:break','''                if not v[0]:break
                if j in (1,5,10,15):
                    packets.append(packet.cpu().clone());coords.append([fr,j,v[9]])''')
src=src.replace('        save(out/', '''        torch.save(dict(steps=torch.stack(packets),meta=coords,edges=state.edges.cpu(),mask=state.mask.cpu()),out/'data'/f'{mode}_{note}_states.pt')
        save(out/''')
exec(compile(src,'sampled-805','exec'))
