"""Dimensionless per-vertex conditioning for recorded cloth worlds."""
import math
import numpy as np
import torch

NAMES = ('dt','young','density','thickness','bend','membrane_damping','bending_damping',
         'mass','gap','fb_scale','compliant_fraction','self_mu','layer_mu','support_mu','curvature')

def log_ratio(x, ref, octaves):
    return max(-2., min(2., math.log2(max(x, ref*1e-8)/ref)/octaves))

def contact_rows(s):
    c,p=s.probe.clip,s.physics
    mu=getattr(c,'friction_pairs',None)
    layers=[i for i,(_,fixed,_) in enumerate(c.fixed) if not fixed]
    supports=[i for i,(_,fixed,_) in enumerate(c.fixed) if fixed]
    if not c.meta['family'].startswith('human'):
        supports.append(len(c.fixed))
    rows=[]
    for i in layers:
        def avg(ids):
            if not ids:return 0.
            return (sum(mu[i][j] for j in ids)/len(ids) if mu is not None else p.friction)-1.
        rows.append([(getattr(c,'fb_scale',100.)-100.)/50.,2*p.fb_width/p.gap-1.,
                     avg([i]),avg([j for j in layers if j!=i]),avg(supports)])
    return rows

def static_rows(s):
    c,p=s.probe.clip,s.physics
    rows=[]; ids=[]
    for mesh,fixed,part in c.fixed:
        if fixed:continue
        m=c.materials[part] if c.materials else {}
        E=m.get('young',p.young);rho=m.get('density',p.density);h=m.get('thickness',p.thickness)
        B=m.get('bending_modulus')
        if B is None:B=E*h**3*p.bending_scale/(12*(1-m.get('poisson',.3)**2))
        a,b,d=np.asarray(mesh.vertices)[np.asarray(mesh.faces)].transpose(1,0,2)
        area=np.linalg.norm(np.cross(b-a,d-a),axis=1)/2
        mass=np.bincount(np.asarray(mesh.faces).ravel(),weights=np.repeat(area*rho*h/3,3),minlength=len(mesh.vertices))
        x=np.empty((len(mass),9),np.float32)
        x[:]=[math.log2(120/p.hz)/2,log_ratio(E,90000,3.5),log_ratio(rho,500,3),
              log_ratio(h,.001,3),log_ratio(B,1e-5,10),
              log_ratio(m.get('membrane_damping_time',0.),2e-5,5),
              log_ratio(m.get('bending_damping_time',0.),3e-5,5),0.,(p.gap-.0006)/.0004]
        x[:,7]=np.clip(np.log2(np.maximum(mass,1e-12)/1e-4)/6,-2,2)
        ids.extend([len(rows)]*len(mass));rows.append(x)
    return np.concatenate(rows),np.asarray(ids,np.int64)

class ClothContext:
    def __init__(self,samples,n):
        a,ids=zip(*(static_rows(s) for s in samples))
        self.static=torch.as_tensor(np.stack(a),device='cuda')
        assert self.static.shape==(len(samples),n,9)
        self.ids=torch.as_tensor(np.stack(ids),device='cuda')
        self.previous=[None]*len(samples)
        self.table=np.zeros((len(samples),int(max(x.max() for x in ids))+1,5),np.float32)
        self.contact=torch.empty((len(samples),n,5),device='cuda')
        self.refresh(samples)

    def refresh(self,samples):
        changed=False
        for i,s in enumerate(samples):
            if self.previous[i] is s.physics:continue
            rows=contact_rows(s)
            self.table[i,:len(rows)]=rows
            self.previous[i]=s.physics
            changed=True
        if changed:
            table=torch.as_tensor(self.table,device='cuda')
            torch.gather(table,1,self.ids[:,:,None].expand(-1,-1,5),out=self.contact)

    def features(self,diagonal):
        curve=diagonal.detach().mean(-1,keepdim=True).clamp_min(1e-12)
        return torch.cat((self.static,self.contact,(torch.log2(curve/1e-3)/12).clamp(-2,2)),dim=-1)

def widen(state):
    """Zero-extend the first layer, its EMA and its Muon momentum."""
    for d,k in [(state['network'],'input_encoder.0.weight'),(state['ema']['network'],'input_encoder.0.weight'),
                (state['optimizers'][0]['state'][0],'momentum_buffer')]:
        assert d[k].shape==(96,10)
        d[k]=torch.nn.functional.pad(d[k],(0,len(NAMES)-1))
    state['physical_context']=NAMES
    return state
