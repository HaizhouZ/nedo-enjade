"""Calibrate existing scalar units in the official network. Same modules, same features."""
import torch,math
from nedo.nn import network as nn
old_feature_channels=nn.feature_channels
def configure(gain=1.,temp=10.):
    def channels(raw,h,mask,rms,scale):
        def f(z):return temp*torch.tanh(z/(rms*gain)/temp)
        return torch.cat((f(raw),f(h.last_gradient.masked_fill(mask,0.)),nn.soft_clip(h.last_update.masked_fill(mask,0.)/scale)),-1)
    nn.feature_channels=channels if (gain,temp)!=(1.,10.) else old_feature_channels
def install(net,ref,direction=1.,scale=1.,controller=1.):
    net.load_state_dict(ref)
    with torch.no_grad():
        for layer,t in ((net.direction_head[-1],direction),(net.scale_head[-1],controller)):
            layer.weight.div_(t)
            layer.bias.div_(t)
    net.initial_scale=1e-4*scale
    return net
