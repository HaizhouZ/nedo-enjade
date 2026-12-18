from pathlib import Path
exec(Path(__file__).with_name('heads.py').read_text().rsplit('exec(compile',1)[0])
src=src.replace('flags=torch.zeros(2,device=\'cuda\',dtype=torch.bool)','flags=torch.zeros(2,device="cuda")').replace('  direction,controller=[torch.where(flags[i],pairs[1][i],pairs[0][i]) for i in (0,1)]','  direction=pairs[0][0];controller=torch.where(flags[0]>0,pairs[1][1],pairs[0][1])+flags[1]').replace('../cubic_al_embedded/train','../cubic_al_control_fb/train')
src=src[:src.index(' for weight,dr,sc')] + """ for weight,factor,first,last in [('base',1,0,0),('r3fb',1,3,3),('earlyfb',1,2,5),('r3_085',.85,0,0),('r3_07',.7,0,0),('r3_115',1.15,0,0),('r3_135',1.35,0,0),('r3_15',1.5,0,0)]:
"""+src[src.index('  with open(dest/'):].replace('head_{weight}','recip_{weight}').replace('[dr if first<=j<=last else 0,sc if first<=j<=last else 0]','[float(first<=j<=last),np.log(factor) if j==3 else 0.]').replace('range(16)],device=\'cuda\',dtype=torch.bool','range(16)],device=\'cuda\',dtype=torch.float32')
exec(compile(src,__file__,'exec'))
