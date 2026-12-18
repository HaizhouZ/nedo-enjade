"""Attribute the loss of the VTO rollout to either head separately on the same starts.
Independent parameters remain identical to the archive.
"""
import torch,sys
from pathlib import Path
import json
from matched import read,holdout,fb
from training.nedo_fb.model import tails
with torch.no_grad(),fb.gpu.stream(fb.gpu.Stream(handle=torch.cuda.current_stream().cuda_stream)):
    direct,scale=tails.direction,tails.scale
    for tag in ('direction_only','scale_only'):
        net,step=read('bounded')
        tails.direction=direct if tag=='direction_only' else torch.tanh
        tails.scale=scale if tag=='scale_only' else torch.tanh
        dest=Path('corrected/ablation')/tag
        dest.mkdir(parents=True,exist_ok=True)
        holdout(net,step,dest)
        a=[x for f in dest.glob('holdout_*.json') for x in json.load(f.open())['records']]
        print(tag,[(x['family'],x['outer']) for x in a if not x['valid']],sum(x['valid'] and x['outer']==50 for x in a),flush=True)
    tails.direction,tails.scale=direct,scale
