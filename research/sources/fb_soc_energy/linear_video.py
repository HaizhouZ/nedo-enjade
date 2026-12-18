import numpy as np,cv2 as c,subprocess
c.setNumThreads(1)
def angles(z):return np.rad2deg(np.unwrap(np.angle((z*z[:1].conj()).sum(-1)),axis=0))
datasets=[]
new=np.load('linear500k/fblinearfast_settled.npz')
end=len(new['stats'])-int(str(new['error'])!='null')
print('end',end,'error',new['error'])
clip=np.load('linear500k/fbclip_settled.npz')
end=min(end,len(clip['stats'])-int(str(clip['error'])!='null'))
assert 600<end<=1800
for path in ['linear500k/fbclip_settled.npz','linear500k/fblinearfast_settled.npz','rollout/PCG5x8_settled.npz']:
 d=np.load(path);q=d['trial'][599:end].reshape(-1,5,2601,3);q[0]=d['q'][599].reshape(5,2601,3);z=q[...,0].astype(float)+1j*q[...,1];datasets.append((z,angles(z)))
b=np.load('../long_fb/full.npz')['body'][600:end+1,:2562];spin=angles(b[...,0].astype(float)-1j*b[...,2])
np.savetxt('linear500k/spin.csv',np.c_[np.arange(600,end+1),spin,*[a for z,a in datasets]],delimiter=',',header='frame,sphere,'+','.join(f'{m}_{i}' for m in ['clip','linear','PCG'] for i in range(1,6)),comments='')
for label,(z,angle) in zip(['clip','linear','PCG'],datasets):
 print(label,'spin',angle[-1],angle[-1].mean(),'sphere',spin[-1])
p=subprocess.Popen('ffmpeg -loglevel error -y -f rawvideo -pix_fmt bgr24 -s 1680x680 -r 30 -i - -c:v libx264 -threads 3 -pix_fmt yuv420p -movflags +faststart linear500k/spin.mp4'.split(),stdin=subprocess.PIPE)
for i in list(range(0,end-599,3))+[end-600]*30:
 im=np.full((680,1680,3),(28,21,16),np.uint8)
 def txt(s,x,y,size=.68,col=(234,236,231)):c.putText(im,s,(x,y),c.FONT_HERSHEY_SIMPLEX,size,col,1,c.LINE_AA)
 txt(f'Frame {600+i}    /    Sphere {spin[i]:.1f} deg    /    Top view    /    0.3x',28,34)
 for j,(z,a) in enumerate(datasets):
  x=280+560*j
  def pt(w):return np.stack([x+355*w.real,345-355*w.imag],-1).round().astype('int32')
  txt(['NeDO 500k  /  clipped input','NeDO 500k  /  linear input','Native PCG 5 x 8'][j],x-245,77,.78)
  c.circle(im,(x,345),71,(75,70,64),-1,c.LINE_AA)
  for l in range(5):
   grid=pt(z[i,l]).reshape(51,51,2)
   col=(117,96,62) if l!=4 else (206,189,76)
   c.polylines(im,[np.ascontiguousarray(v) for g in (grid,grid.transpose(1,0,2)) for v in g[::5]],False,col,1,c.LINE_AA)
   c.circle(im,tuple(grid[0,0]),5,(72,180,254),-1,c.LINE_AA)
  c.arrowedLine(im,(x,345),tuple(pt(.2*np.exp(1j*np.deg2rad(spin[i])))),(246,244,240),3,c.LINE_AA,tipLength=.18)
  txt(f'Mean rotation   {a[i].mean():.1f} deg',x-235,627,.76)
  txt(f'Inner  {a[i,0]:.1f}     Outer  {a[i,4]:.1f}',x-235,659,.62)
 if i in (600, end-600):c.imwrite(f'linear500k/rotation_{600+i}.png',im)
 p.stdin.write(im.tobytes())
p.stdin.close();assert p.wait()==0
