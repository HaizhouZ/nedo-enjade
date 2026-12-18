"""Test the actual callback control flow on ten frames using the preceding frozen baseline."""
from pathlib import Path
import sys
file=Path('benchmark.py')
s=file.read_text()
a="weights=Path('../weights_'+tag+'.pt')"
assert s.count(a)==1
s=s.replace(a,"weights=Path('../../../nedo-fb-natural-schur-soc-500k/run/weights_500000.pt')")
a=' assert meter.i.item()==count*outer'
assert s.count(a)==1
s=s.replace(a,a+"""
 print('adaptive rotation callback PASS',k, 'drop_um',state.predictors[o].drop.mean().item()*1e6)
 assert 0<state.predictors[o].drop.mean().item()<0.00011
 return""")
sys.argv=[sys.argv[0],'check','15','8','610']
exec(compile(s,str(file),'exec'))
