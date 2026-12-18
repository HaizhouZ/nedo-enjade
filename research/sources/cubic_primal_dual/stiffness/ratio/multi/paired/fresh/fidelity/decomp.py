from filter import *
from nedo.nn.network import LearnedOptimizer
import models
def teacher(src):
 model=models.loadnet(src.split('_',1)[1],LearnedOptimizer)
 return model
def parts(net,x,G):
 X=-10*t.tanh(x[:,:,:,[0,1]].transpose(-1,-2).flatten(-2)*.1)
 X=t.cat((X,10*t.tanh(x[:,:,:,2]*.1)),2).flatten(0,1)
 h=net.input_encoder(X)
 b=net.blocks[0]
 z=b.norm1(h);msg=b.projection(z)
 pre=h+G.neighbor_mean(msg)
 std=b.norm2(pre)
 mid=b.mlp[0](std)
 proj=b.mlp[2](nn.functional.gelu(mid))
 hid=net.output_norm(pre+proj)
 return dict(x=X,h=h,z=z,msg=msg,pre=pre,std=std,mid=mid,proj=proj,hid=hid,dirs=net.direction_head[0](hid))
if __name__=='__main__':
 t.set_grad_enabled(False)
 src=sys.argv[1];net=teacher(src)
 G=graph(here/src,15)
 ds=data(here/src,[605])
 P=parts(net,ds[0],G)
 for k,x in P.items():
  a=x-x.mean(0)
  v=t.linalg.eigvalsh((a.T@a).double()).flip(0).clamp_min(0)
  print(k,x.std().item(),x.abs().max().item(),t.quantile(x.abs().flatten()[::17],.99).item(),t.searchsorted(v.cumsum(0)/v.sum(),t.tensor([.95,.99,.999,.9999,.99999],device='cuda')).tolist())
 print('check',((net.direction_head(P['hid']).tanh().view_as(ds[1])-ds[1]).norm()/ds[1].norm()).item())
