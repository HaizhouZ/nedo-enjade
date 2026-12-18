from pathlib import Path
import os,sys,csv
root=Path.cwd()
sys.path[:0]=[str(root),str(root/'rms_scope')]
import fb,scopes
sys.path.insert(0,str(root/'rms_scope/precondition'))
from matrices import fill
REG=float(os.environ.get("REG",".01"))
RELAX=os.getenv("RELAX","1")=="1"
import nedo.nn.network as nn
from training.enjade_matrix import apply_cloth_matrix_views
from enjade.common.fields import Field
dest=Path(__file__).resolve().parent/sys.argv[1]
dest.mkdir(exist_ok=False)
import torch
home=Path(__file__).resolve().parent
models={}
for it in map(int,os.getenv('EVAL_STEPS','450000,500000').split(',')):
 for name in ['w96d1','soc']:
    folder=root.parent if name=='w96d1' else home/'run'
    ck=torch.load(folder/f'weights_{it:06d}.pt',weights_only=True,map_location='cpu')
    assert ck['iteration']==it and ck['objective']==('enjade-frozen-schur-natural-post-soc-fb-v1-adaptive-warm-physical-time' if name=='w96d1' else 'enjade-frozen-symmetric-soc-curvature-post-soc-fb-v2-adaptive-warm-physical-time')
    config=ck['config']['network']
    assert config['width']==96 and config['depth']==1
    model=nn.LearnedOptimizer(**config).cuda().eval()
    model.load_state_dict(ck['network'])
    models[name+'_'+str(it)]=model
src=Path('sensitivity/original.py').read_text()
s=Path('sensitivity/paired.py').read_text()
exec(s[s.index('def sub('):s.index("sub(' for k in range(first,count+1):")])
snap=" op=state.local.contacts[o]"+s.split("''' op=state.local.contacts[o]")[1].split(' scales=[25')[0]
code=Path('dual_probe/hook.inc').read_text()
cg=code[code.index(' views=state.local.views'):code.index(' torch.save(dict(mass=')]
cg=cg.replace('return apply_cloth_matrix_views(views,t,en)[:n]','return apply_cloth_matrix_views(views,t,(state.local.diag[o]==0).all().int().reshape(1))[:n]')
cg=cg.replace("range(100)","range(50)")
cg=cg.replace('def cg(b):','def cg(b,iters):').replace('range(50)','range(iters)').replace('if it==49:', 'if it==iters-1:')
sub(' for k in range(first,count+1):',snap+cg+Path(__file__).with_name('matched.inc').read_text()+' for k in range(first,count+1):')
sub('  def start():','''  def blend(raw,mask):return scopes.groups(raw,mask,state.graph,'blend_ring')
  nn.free_rms=blend
  def start():''')
sub('   meter.record()','   pass')
sub('  if meter.i.item()!=k*outer:', '  if False:')
sub('   else:g1.replay()', '''    nn.free_rms=scopes.free_rms
    graphs={}
    for name,model in models.items():
     state.net=model
     graphs[name]=capture(step)
    state.net=net
    nn.free_rms=blend
    graphs['mix']=g2
    graphs['ref']=capture(lambda:pcstep(50))
    readgraph=capture(read)
   else:g1.replay()
   if k in checkframes:branch(k)''')
src=src[:src.index(' if trace_load:return')]+'''
 if error:raise RuntimeError(error)
 fp.close()
'''+ "\nif __name__=='__main__':"+src.rsplit("if __name__=='__main__':",1)[1]
checkframes=list(map(int,os.environ['FRAMES'].split(','))) if 'FRAMES' in os.environ else range(605,1096,10)
sys.argv=[sys.argv[0],'500000','15','8',os.getenv('LAST','1095')]
exec(compile(src,'<trial benchmark>','exec'))
