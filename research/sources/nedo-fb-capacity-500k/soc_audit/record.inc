 def dump(k,j,tag,**extra):
  import numpy as np
  stat,rows,keys,hs,dat,c,p=op.inputs
  s=rows.flatten()[:min(int(stat[0,1]),op.cap)].long()
  s=s[(s>=0)&(s<op.cap)]
  s=s[c.flatten()[s]>0]
  key=keys.reshape(2,-1)[:,s].T
  same=(key==op.keys.reshape(2,-1)[:,s].T).all(1)
  data=dict(x=op.x,idx=s,key=key,hs=hs.reshape(-1,8)[s],dat=dat.reshape(-1,op.cap).T[s],c=c.flatten()[s],
            p=p.reshape(-1,20)[s],old=op.old[s],same=same,inv=inv,w=op.i[0,Field.mesh_width].view(torch.float32),
            b=state.backend.outputs[o][:n],rhs=op.rhs[:n],bulk=-op.free.r[:n],metric=op.metric,g=op.g[:n],**extra)
  np.savez(f'{k}-{j}-{tag}.npz',**{a:t.detach().cpu().numpy() for a,t in data.items()})
