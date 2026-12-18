import sys
from pathlib import Path
root=Path(__file__).resolve().parent.parent
sys.path.insert(0,str(root))
src=(root/'sign.py').read_text()
osc=(root/'normal_law'/'over.py').read_text()
proj=osc.split("src=src.replace(' idx=0',\"\"\"")[1].split('"""')[0]
probe=osc.split("  wb.sel.copy_")[1].split('"""')[0]
src=src.replace(" idx=0",proj+"\n paired=torch.zeros(8,device='cuda',dtype=torch.bool)\n pairs=[]")
src=src.replace("  with torch.no_grad():ok,finite,_,_=wb.run(sel,train=False)","  wb.sel.copy_"+probe+"""
  bracket=(preV[:,2]<0)&(points[:,0]<0)&(points[:,1]>points[:,0])&(points[:,2]>points[:,1])&(points[:,3]>points[:,2])
  assert restore.max().item()<1.e-4
""")
src=src.replace("   data=recv(nbyte+12)","   paired.copy_(bracket & torch.from_numpy(np.frombuffer(recv(8),dtype=np.bool_).copy()).cuda())\n   pairs.append(paired.clone())\n   data=recv(nbyte+12)")
src=src.replace("  else:send(poshash+","  else:send(bracket.cpu().numpy().tobytes()+poshash+")
src=src.replace("  def update():","  def update():")
src=src.replace("   if label[2]=='S':","""   if label[2] in ['P','O']:
    mask=paired if label[2]=='P' else ~paired
    w=a.clone();w[...,2]=torch.where(mask[:,None],torch.copysign(a[...,2],b[...,2]),a[...,2])
   elif label[2]=='S':""")
src=src.replace("prefix=f'sign_{source}_{checkpoint}_{label}'","prefix=f'normal_law/cross_{checkpoint}_{label}'")
src=src.replace("trace=torch.stack(trace)","paired=torch.stack(pairs).cpu().numpy(),trace=torch.stack(trace)")
src=src.replace("  torch.save(dict(net=net.state_dict(),fixed=read()),here/f'{prefix}.pt')","")
src=src.replace(' net.forward=forward',' net.forward=forward')
# Bind the mask before the first captured VJP.
exec(compile(src,__file__,'exec'))
