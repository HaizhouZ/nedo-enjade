from pathlib import Path
root=Path(__file__).resolve().parent
base=(root.parent/'modulation/modulate.py').read_text().split(' # Apply changes')[0].replace("root=dest/'modulation'","root=dest/'isolate'")
(root/'run.py').write_text(base+(root/'body.inc').read_text())
