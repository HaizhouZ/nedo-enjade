"""Track readout weight drift separately from the actual gain bound at a unit gate."""
from pathlib import Path
import torch
import csv
root=Path(__file__).resolve().parent
def measure(p):
    s=torch.load(p,map_location='cpu',weights_only=True)['network']
    w=s['value.weight'].double().view(96,8,6)
    v=torch.cat([w[:,:,:3].sum(1),w[:,:,3:].flatten(1)],1)
    o=s['out.weight'].double()
    bound=((o.T@o)*(v@v.T)).abs().sum().sqrt()
    g=torch.linalg.svdvals(o@v).max()
    a=torch.linalg.svdvals((o@v)[:,:3]).max()
    return [int(p.stem.split('_')[-1]),float(a),float(g),float(bound),float(g/torch.clamp(bound/1.32,min=1)),float(s['bc_norm.weight'].abs().max()),float(torch.cat([x.flatten() for x in s.values()]).norm())]
if __name__=='__main__':
    with open(root/'gains.csv','w') as f:
        out=csv.writer(f)
        out.writerow(['step','self_unit','joint_unit','bound_unit','normalized_joint_unit','BC_peak','parameter_norm'])
        for path in sorted((root/'run').glob('weights_*.pt')):out.writerow(measure(path))
