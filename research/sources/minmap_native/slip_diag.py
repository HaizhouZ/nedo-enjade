import torch,triton,triton.language as T
from enjade.common import runtime as gpu
from enjade.common.fields import Field
@triton.jit
def _save(S,C):
 T.store(C,T.load(S+1))
@triton.jit
def _tick(I):
 T.store(I,T.load(I)+1)
@triton.jit
def _slip(C,I,R,H,D,F,Q,A,O,B:T.constexpr):
 j=T.program_id(0)*B+T.arange(0,B)
 valid=j<T.load(C)
 s=T.load(R+j,valid,-1)
 valid=valid&(s>=0)&(s<65536)
 s=T.where(valid,s,0)
 a=s*20
 nx=T.load(H+s*8+4);ny=T.load(H+s*8+5);nz=T.load(H+s*8+6)
 fx=T.load(F+a+17);fy=T.load(F+a+18);fz=T.load(F+a+19)
 fn=nx*fx+ny*fy+nz*fz
 active=valid&(fn>1e-8)
 tx=fx-fn*nx;ty=fy-fn*ny;tz=fz-fn*nz
 ft=T.sqrt(tx*tx+ty*ty+tz*tz)
 x=T.full((B,),0.,T.float32);y=x;z=x;u=x;v=x;w=x;px=x;py=x;wt=x
 lo=T.full((B,),7,T.int32);hi=T.full((B,),-1,T.int32)
 for c in T.static_range(4):
  i=T.load(F+a+c).to(T.int32,bitcast=True)
  b=T.load(F+a+4+c)
  use=(i>=0)&(i<15953)&(b!=0.)
  layer=T.where(i>=15567,6,i//2601)
  lo=T.minimum(lo,T.where(use,layer,7));hi=T.maximum(hi,T.where(use,layer,-1))
 for c in T.static_range(4):
  i=T.load(F+a+c).to(T.int32,bitcast=True)
  b=T.load(F+a+4+c)
  use=(i>=0)&(i<15953)&(b!=0.)
  b=T.where(use,b,0.)
  ix=T.where(use,i*3,0)
  X=T.load(Q+ix);Y=T.load(Q+ix+1);Z=T.load(Q+ix+2)
  x+=b*X;y+=b*Y;z+=b*Z
  u+=b*T.load(A+ix);v+=b*T.load(A+ix+1);w+=b*T.load(A+ix+2)
  side=T.where(hi>=5,i<13005,i//2601==hi)
  px+=T.where(side,b*X,0.);py+=T.where(side,b*Y,0.);wt+=T.where(side,b,0.)
 dx=T.load(D+s);dy=T.load(D+65536+s);dz=T.load(D+131072+s)
 x=(x-dx)*300.;y=(y-dy)*300.;z=(z-dz)*300.
 u=(u-dx)*300.;v=(v-dy)*300.;w=(w-dz)*300.
 vn=x*nx+y*ny+z*nz;va=u*nx+v*ny+w*nz
 x-=nx*vn;y-=ny*vn;z-=nz*vn
 u-=nx*va;v-=ny*va;w-=nz*va
 speed=T.sqrt(x*x+y*y+z*z);accepted=T.sqrt(u*u+v*v+w*w)
 diff=T.sqrt((u-x)*(u-x)+(v-y)*(v-y)+(w-z)*(w-z))
 mu=T.load(D+12*65536+s)
 group=T.where(hi==5,0,T.where(hi==6,1,T.where(hi==lo,6,T.where(hi==lo+1,hi+1,7))))
 dst=O+(T.load(I)*8+group)*18
 torque=px*ty-py*tx
 values=(1.+fn*0.,fn,ft,speed,accepted,fn*speed,fn*accepted,torque,px*fy-py*fx,tx*x+ty*y+tz*z,tx*u+ty*v+tz*w,fn*diff,T.where(ft>=.98*mu*fn,fn,0.),T.abs(torque),fn*mu,T.where(lo==0,fn,0.),fn*T.sqrt(px*px+py*py),T.abs(ft-T.minimum(ft,mu*fn)))
 for k in T.static_range(18):
  T.atomic_add(dst+k,values[k],mask=active,sem='relaxed')
class Meter:
 def __init__(self,o,count,outer):
  h=o.contact.history
  self.data=torch.zeros(count,outer,8,18,device='cuda')
  self.i=torch.zeros(1,dtype=torch.int32,device='cuda')
  self.c=torch.zeros_like(self.i)
  self.status=torch.from_dlpack(o.integration.status)
  self.args=[torch.from_dlpack(t) for t in (h.rows,h.state,h.data,o.assembly.contact_inputs,o.integration.trial,o.integration.anchor)]
  assert all(t.is_contiguous() for t in self.args)
  self.trial=self.args[-2].view(-1,3)
  m=o.integration.integers[0,Field.particle_mass].item()
  self.mass=torch.from_dlpack(o.integration.scalars)[0,m:m+13005].clone()
  def save():_save[(1,)](self.status,self.c)
  def measure():
   _slip[(512,)](self.c,self.i,*self.args,self.data,128)
   _tick[(1,)](self.i)
  save();self.c.zero_();measure();self.i.zero_()
  original=o.finish_outer
  self.final=False
  def wrapped(accept=None):
   with torch.cuda.stream(torch.cuda.ExternalStream(gpu.current_stream().cuda_stream)):save()
   original(o.final_accept if self.final else accept)
   with torch.cuda.stream(torch.cuda.ExternalStream(gpu.current_stream().cuda_stream)):measure()
  o.finish_outer=wrapped
