from pathlib import Path
s=Path("stiffness/probe.py").read_text().split(" # Same initial")[0]
Path('stiffness/regularity/refresh.py').write_text(s+Path('stiffness/regularity/refresh.inc').read_text())
