from pathlib import Path
d=Path(__file__).resolve().parent
s=(d/'branch.inc').read_text()
s=s[:s.index('  # All historical')]+s[s.index('  early.copy(True)'):s.index('  pred=view')]+(d/'cross.inc').read_text()+s[s.index(' end=int'):]
s=s.replace("os.getenv('NAME','branches')","os.getenv('NAME','cross')").replace('rows0,keys0,st0=get()', 'rows0,keys0,st0=get()')
(d/'crossbody.inc').write_text(s)
