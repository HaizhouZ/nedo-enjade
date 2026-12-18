from pathlib import Path
exec(Path(__file__).with_name('heads.py').read_text().rsplit('exec(compile',1)[0])
src=src.replace('flags=torch.zeros(2,','flags=torch.zeros(3,').replace('  direction,controller=[torch.where(flags[i],pairs[1][i],pairs[0][i]) for i in (0,1)]','  direction=pairs[0][0];controller=torch.where(flags,pairs[1][1],pairs[0][1])')
start=src.index(' for weight,dr,sc')
src=src[:start]+""" for weight,axes,first,last in [('base','',0,0),('r2','xyz',2,2),('r3','xyz',3,3),('r4','xyz',4,4),('r5','xyz',5,5),('r23','xyz',2,3),('z','z',2,5),('xy','xy',2,5),('early','xyz',2,5),('repeat','',0,0)]:
"""+src[src.index('  with open(dest/'):].replace('head_{weight}', 'pulse_{weight}').replace('[dr if first<=j<=last else 0,sc if first<=j<=last else 0]', '[ax in axes and first<=j<=last for ax in "xyz"]')
exec(compile(src,__file__,'exec'))
