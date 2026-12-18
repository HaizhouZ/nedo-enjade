from pathlib import Path
s=Path('../../cloud/f200/native_full/eval.py').read_text()
s=s[:s.index('panel=json')] + '''from sphere import clip
from types import SimpleNamespace
sampler=SimpleNamespace(cache=lambda *args:clip)
a=np.load('frame.npz')
clip.state=a['q'],a['v'],a['y']
assert clip.state[0][:13005,2].min()<.1
nets={}
''' +s[s.index('from dt_encoding'):]
s=s.replace('../feedback/step-80.pt','../../cloud/f200/feedback/step-80.pt')
s=s[:s.index(' hz=300')] + ' hz=300\n' +s[s.index(' s=setup(sample_at'):]
s=s[:s.index(' for i in [\'6\'')] + ''' test('720',dict(source='sphere',frame=720,path='frame.npz'))
'''
s=s.replace('for rep in range(3)','for rep in range(1)')
Path('measure.py').write_text(s)
