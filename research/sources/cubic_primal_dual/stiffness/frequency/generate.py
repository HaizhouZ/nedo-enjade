from pathlib import Path
p=Path(__file__).resolve().parent
src=(p.parent/'late_match/main.py').read_text().split(' def record(')[0]
profile=(p.parent/'history/replay.py').read_text().split(' area=arena.Area()')[1].split(' w,o=probe.world')[0]
src=src.split(' area=arena.Area()')[0]+' area=arena.Area()'+profile+' w,o=probe.world'+src.split(' w,o=probe.world')[1]
fork=(p.parent/'history/branch.inc').read_text().split(' chunks=')[1].split(' early=Fork()')[0]
(p/'test.py').write_text(src+' be=state.backend\n chunks='+fork+(p/'body.inc').read_text())
