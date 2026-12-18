import json, numpy as np
for src in ['../fb_soc_schur/train','short']:
 with open(src+'/train.jsonl') as f:r=[json.loads(l) for l in f if json.loads(l)['step']<=6000]
 print(src,r[-1]['step'],r[-1]['step']/r[-1]['seconds'])
 for k in ['accepted_fraction','backprop_fraction','grad_norm','raw_sample_grad_max','unit_sample_grad_max','soc_J','balance_rms','memory_gib']:
  v=np.array([x[k] for x in r]);print(k,'median max',np.median(v),v.max())
 print('nonfinite',sum(not np.isfinite(x['grad_norm']) for x in r))
