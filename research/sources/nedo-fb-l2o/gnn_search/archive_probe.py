import tempfile
from shinka.database import Program,ProgramDatabase,DatabaseConfig
with tempfile.TemporaryDirectory() as t:
 cfg=DatabaseConfig(db_path=t+'/tmp.db',num_islands=1,parent_selection_strategy='tournament',archive_size=16)
 db=ProgramDatabase(cfg,embedding_model='')
 for i in range(4): db.add(Program(id=str(i),code='x='+str(i),language='python',correct=True,generation=i,combined_score=float(i),island_idx=0))
 print(db.sample(target_generation=4)[0].id)
 db.close()
