from pathlib import Path
s=Path('../../cloud/f200/native_full/worker.py').read_text()
s=s.replace('    def correction():','''    logbuf=[torch.zeros_like(force) for _ in range(5)]
    records=[]
    def correction():''').replace('            old_full = torch.stack(backend.trials)','''            for dst,src in zip(logbuf,(force,update,trial_step,proposal,torch.zeros_like(force))):dst.copy_(src)
            old_full = torch.stack(backend.trials)''').replace('            final_force = free_nodes(torch.stack(rhs))','''            final_force = free_nodes(torch.stack(rhs))
            logbuf[4].copy_(final_force)''').replace('            if trace_rms is not None:\n                trace_rms.append','''            records.append(torch.stack(logbuf))
            if trace_rms is not None:
                trace_rms.append''').replace('    return run, stage\n','    return run, stage,records,backend,apply_basis\n')
Path('audit_worker.py').write_text(s)
s=Path('test_single.py').read_text().split('def test(i,r):')[0].replace('import worker','import audit_worker as worker').replace("target=Path(sys.argv[1])","target=Path('diagnosis')")
Path('audit_setup.py').write_text(s)
