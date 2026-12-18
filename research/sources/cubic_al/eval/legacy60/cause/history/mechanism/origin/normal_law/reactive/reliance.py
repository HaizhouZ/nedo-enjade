import torch, csv
from pathlib import Path
from evaluate import *
import policy
d=Path(__file__).resolve().parent
vectors=torch.load(d/'result_same.pt',map_location='cuda',weights_only=True)
actual=next(csv.DictReader(open(d/'result.csv')))
net=policy.model()
g=torch.tensor([float(x['gZ']) for x in csv.DictReader(open(d/'result.csv')) if x['train']=='probe_ctrl' and int(x['j']) in (2,3,5,10,15)],device='cuda')
x=vectors.view(60,15,-1)[:,[1,2,4,9,14],:].reshape(300,-1)
with torch.no_grad(), open(d/'reliance.csv','w') as f:
 w=csv.writer(f);w.writerow('domain mode shuffle_change useful_effect deltaZ'.split())
 for dom in ['two','four']:
  for mode in policy.modes:
   head=policy.newhead(net)
   head.load_state_dict(torch.load(d/f'{dom}_{mode}_600.pt',weights_only=True,map_location='cpu')['state'])
   def ctrl(s):return (2*(head(s*policy.mask_for(mode))/2).tanh()-1)[:,2]
   base=ctrl(x)
   shuffle=[]
   for k in [1,5,13,24,35]:
    xx=x.clone();xx[:,96:]=x[:,96:].roll(5*k,0)
    shuffle.append((ctrl(xx)-base).expm1().abs())
   effect=torch.cat(shuffle).median().item()*100
   delta=(base-net.scale_controller(x[:,:96])[:,2])
   w.writerow([dom,mode,effect,float((delta*g<0).float().mean()),float(delta.expm1().median()*100)])
