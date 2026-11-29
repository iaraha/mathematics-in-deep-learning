import torch
import numpy as np
import random

def seed_all(seed_value):
    seed = seed_value
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    if torch.backends.mps.is_available():
        torch.mps.manual_seed(seed)
    try:
        import torch_xla.core.xla_model as xm
    except ImportError:
        pass
    else:
        if xm.get_xla_supported_devices('TPU'):
            xm.set_rng_state(seed)
    torch.backends.cudnn.deterministic = True
