import runpy,sys
sys.argv=['verify_plane.py','cuda']
runpy.run_path('verify_plane.py',run_name='__main__')
sys.argv=['evaluate.py','010000']
runpy.run_path('evaluate.py',run_name='__main__')
