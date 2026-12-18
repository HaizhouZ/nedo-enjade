from pathlib import Path
d=Path(__file__).resolve().parent
src=(d.parent/'fbtrace15.py').read_text().replace("with_name('embed.py')","parent.parent/'old.py'").replace("src=Path(__file__).parent.parent/'old.py'.read_text()","src=(Path(__file__).parent.parent/'old.py').read_text()").replace("'fbtrace15'","'native'")
exec(compile(src,__file__,'exec'))
