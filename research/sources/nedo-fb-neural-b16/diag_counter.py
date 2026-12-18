"""Reuse the read-only rollout probe on identical inputs to compare gradients.
Do not update the policy. Store two reductions of the exact same gradients."""
from pathlib import Path
s=Path('diag_training.py').read_text()
s=s.replace('    w.inspect_data=', '    w.graw=raw.detach()\n    w.gunit=unit.detach()\n    w.inspect_data=')
s=s.replace('    samples=[]','    pairs=[]\n    samples=[]')
s=s.replace("for k in (6000,50000,400000)","for k in (6000,400000)")
s=s.replace("'moving_support_4_layers','obstacle','layered3','human_vto','human_single','human_layered'","'moving_support_4_layers','obstacle','layered3','human_vto'")
s=s.replace('                for i,j in enumerate(perm):','''                mask=torch.tensor([int(j in alive) for j in perm], device='cuda')[:,None]
                raw=(w.graw*mask).sum(0)/16
                unit=(w.gunit*mask).sum(0)/16
                if raw.norm().item()>0:
                    pairs.append((name,k,t,len(alive),raw.cpu(),unit.cpu()))
                for i,j in enumerate(perm):''')
s=s.replace("        save(f'diagnosis/{arm}_training.csv',samples)","        torch.save(pairs,f'diagnosis/{arm}_grads.tmp');os.replace(f'diagnosis/{arm}_grads.tmp',f'diagnosis/{arm}_grads.pt')")
exec(compile(s,'replay-counter','exec'))
