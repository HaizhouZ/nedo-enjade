from examples.scenes import generated_scene
import numpy as np,yaml
from pathlib import Path
p=Path.home()/'Documents/nedo-official/examples/configs'
s=generated_scene(yaml.safe_load((p/'sphere.yaml').read_text()),p,1/300,'cpu')
np.savez('full.npz',x=s.positions.numpy(),v=s.velocity.numpy(),f=s.faces.numpy(),b=s.body_faces.numpy(),body=np.stack([s.body_at(i/300).numpy() for i in range(1801)]))
