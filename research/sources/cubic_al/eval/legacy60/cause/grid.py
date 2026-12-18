from pathlib import Path
exec(Path(__file__).with_name('fixedscale.py').read_text().rsplit('exec(compile',1)[0])
src=src.replace(" for weight,t,axes in", """ law='F' if Path.cwd().name.endswith('control_fb') else 'C'
 for weight,t,axes in""")
a=src.index(' for weight,t,axes in')
b=src.index('  with open(dest/',a)
src=src[:a]+""" for name in ['cubic_al_embedded','cubic_al_control_fb']:
  who='C' if name=='cubic_al_embedded' else 'F'
  ck=torch.load(f'../{name}/train/weights_500000.pt',map_location='cpu',weights_only=True)['network']
  net.load_state_dict(ck)
  for t in [.85,1.,1.15,1.35]:
   weight=law+who+str(round(t*100));axes='xyz'
"""+''.join(' '+l for l in src[b:src.index('if __name__')].replace('constant_{weight}','grid_{weight}').splitlines(keepends=True))+src[src.index('if __name__'):]
exec(compile(src,__file__,'exec'))
