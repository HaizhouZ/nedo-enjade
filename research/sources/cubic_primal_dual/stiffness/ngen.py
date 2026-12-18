from pathlib import Path
s=Path('loads.py').read_text()
s=s[:s.index(' def stats(')]
s=s.replace("if sys.argv[1]=='old':","if sys.argv[1]=='fb':").replace(" here=Path(__file__).resolve().parent"," here=Path.cwd()").replace("dest=Path(__file__).resolve().parent/'eval'","dest=Path.cwd().parent/'cubic_primal_dual/stiffness'").replace("('../official_fb/train/weights_500000.pt' if not tag.isdigit() else f'train/weights_{tag}.pt')","'../official_fb/train/weights_500000.pt'")
Path('stiffness/noise.py').write_text(s+Path('stiffness/noise.inc').read_text())
