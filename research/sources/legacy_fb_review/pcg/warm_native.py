from pathlib import Path
src=Path('paired_load.py').read_text()
assert src.count('cfg.solver.inner=8')==1
src=src.replace('cfg.solver.inner=8','cfg.solver.inner=100').replace("open('paired_load.csv'", "open(Path(__file__).resolve().parent/'warm_native.csv'")
src=src.replace('test=k>600 and k%5==0','test=k>600 and k%10==5')
exec(compile(src,'<native 100 warm comparison>','exec'))
