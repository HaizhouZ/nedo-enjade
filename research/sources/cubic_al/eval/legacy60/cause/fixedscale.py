from pathlib import Path
exec(Path(__file__).with_name('heads.py').read_text().rsplit('exec(compile',1)[0])
src=src.replace('flags=torch.zeros(2,device=\'cuda\',dtype=torch.bool)','flags=torch.zeros(3,device="cuda")').replace('  direction,controller=[torch.where(flags[i],pairs[1][i],pairs[0][i]) for i in (0,1)]','  direction=pairs[0][0];controller=pairs[0][1]+flags')
src=src[:src.index(' for weight,dr,sc')] + """ for weight,t,axes in [('r3_1',1.,'xyz'),('r3_115',1.15,'xyz'),('r3_135',1.35,'xyz'),('r3_15',1.5,'xyz'),('r3_085',.85,'xyz'),('r3_135z',1.35,'z'),('r3_15z',1.5,'z'),('r3_135xy',1.35,'xy')]:
"""+src[src.index('  with open(dest/'):].replace('head_{weight}','constant_{weight}').replace('[dr if first<=j<=last else 0,sc if first<=j<=last else 0]','[np.log(t) if j==3 and ax in axes else 0. for ax in "xyz"]').replace('range(16)],device=\'cuda\',dtype=torch.bool','range(16)],device=\'cuda\',dtype=torch.float32')
exec(compile(src,__file__,'exec'))
