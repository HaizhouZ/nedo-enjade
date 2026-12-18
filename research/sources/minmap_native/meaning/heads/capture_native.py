from pathlib import Path
source=Path(__file__).resolve().parents[3]/'cubic_al/eval/legacy60/old.py'
home=Path(__file__).resolve().parents[1]
base=(home.parent/'capture_states.py').read_text()
s=base[base.index('src=Path'):].replace("Path('cold.py')","source").replace("Path(__file__).resolve().parent/'meaning'","home")
exec(compile(s,__file__,'exec'))
