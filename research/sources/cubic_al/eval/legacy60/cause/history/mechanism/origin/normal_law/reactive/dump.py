import torch,numpy as np
from pathlib import Path
d=Path(__file__).resolve().parent
np.save(d/'sphere_x.npy',torch.load(d/'result_same.pt',map_location='cpu',weights_only=True).numpy())
