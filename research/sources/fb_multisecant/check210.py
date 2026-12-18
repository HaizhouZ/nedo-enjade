import sys,os,runpy
sys.argv=['rotate210.py','fbmultisecant_settled','15','8','1800']
runpy.run_path(sys.argv[0],run_name='__main__')
os.execv(sys.executable,[sys.executable,'-u','fixed210.py'])
