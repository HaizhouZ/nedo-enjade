from pathlib import Path
s=Path("stiffness/probe.py").read_text().split(" # Same initial")[0]
Path('stiffness/regularity/capture.py').write_text(s+Path('stiffness/regularity/capture.inc').read_text())
