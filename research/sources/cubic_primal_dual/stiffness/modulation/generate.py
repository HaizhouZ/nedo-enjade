from pathlib import Path
root=Path(__file__).resolve().parent
base=(root.parent/'frequency/test.py').read_text()
base=base.split(' def evaluate():')[0].replace("root=dest/'frequency'","root=dest/'modulation'")
(root/'modulate.py').write_text(base+(root/'body.inc').read_text())
