from pathlib import Path
s=Path('../../cloud/f200/native_full/worker.py').read_text()
s=s.replace('    assert args.updates==500000','    assert args.updates==6000 and not args.online_physics')
s=s.replace('    network.smcg_supervision = args.smcg_supervision','    network.kind="step"; network.odd=False; network.dt_encoding="log"\n    network.smcg_supervision = args.smcg_supervision')
s=s.replace('    from training.interleaved_cloth import Rotation','    from single_rotation import Rotation')
s=s.replace('    context = torch.tensor([encode_dt','    assert all(s.physics.hz==300 for s in samples)\n    context = torch.tensor([encode_dt')
s=s.replace('    config.update(temporal=', '    config.update(dt_encoding="log",fixed_hz=300,feedback_kind="step")\n    config.update(temporal=')
s=s.replace('step%5000==0','step%2000==0')
Path('train_single.py').write_text(s)
s=Path('../../cloud/lab/training/interleaved_cloth.py').read_text()
s=s[:s.index('        if (')] + '        assert len(self.cloth)==3 and not self.human\n'+s[s.index('        if state is None:'):]
s=s[:s.index('        self.slots =')] + '''        self.slots = [(key,8) for key in self.cloth]

'''+s[s.index('    def state(self):'):]
Path('single_rotation.py').write_text(s)
s=Path('../fb_sphere/measure.py').read_text().replace("a=np.load('frame.npz')","a=np.load('../fb_sphere/frame.npz')").replace("w=torch.load('../../cloud/f200/feedback/step-80.pt',map_location='cpu',weights_only=True)","w=torch.load('fit/checkpoint.pt',map_location='cpu',weights_only=False)['ema']").replace(' if exact:\n  o=s.owner',' if exact:\n  s.owner.linesearch=None\n if False:\n  o=s.owner')
s=s[:s.index(' if False:')]+s[s.index(' for name,(net,head) in nets.items()'):]
Path('test_single.py').write_text(s)
