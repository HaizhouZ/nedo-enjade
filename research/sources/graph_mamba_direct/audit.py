"""Read-only monitoring of parameter updates and the unit-gate readout. Does not edit weights."""
import torch,csv
from pathlib import Path
def inspect(files):
    prev=None
    for p in files:
        ck=torch.load(p,map_location='cpu',weights_only=True)
        assert ck['graph_model']=='mamba-row-soc'
        s=ck['network']
        o=s['out.weight'].double()
        v=s['value.weight'].double().reshape(96,8,6)
        w=v[:,:,:3].sum(1)
        mat=torch.cat((w,v[:,:,3:].flatten(1)),1)
        self_gain=torch.linalg.svdvals(o@w)[0].item()
        total_gain=torch.linalg.svdvals(o@mat)[0].item()
        params=torch.cat([t.flatten() for t in s.values()])
        assert torch.isfinite(params).all()
        yield (ck.get('iteration',0), self_gain, total_gain, params.norm().item(), (params-prev).norm().item() if prev is not None else 0)
        prev=params
if __name__=='__main__':
    with open('audit.csv','w') as f:
        writer=csv.writer(f)
        writer.writerow(['step','unit_gate_self_spectral_norm','unit_gate_joint_spectral_norm','param_norm','delta_norm'])
        for row in inspect([Path('run/initial.pt'),*sorted(Path('run').glob('weights_*.pt'))]):
            writer.writerow(row)
            print(row)
