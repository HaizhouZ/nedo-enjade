"""Only change the controller inputs. Keep Value, memory and readout linear."""
import torch,graph_policy
ref=1e-3  # sqrt(J), fixed across samples, timesteps and channels
original=graph_policy.control_features
def symlog_features(v,old,last):
    z=torch.cat((v,old,last),-1)
    return z.sign()*torch.log1p(z.abs()/ref)
def configure(arm):
    assert arm in ('control','log','term','both')
    graph_policy.control_features=symlog_features if arm in ('log','both') else original

def should_end(pre,post,initial):
    return post>4.*max(initial,1.e-6)
