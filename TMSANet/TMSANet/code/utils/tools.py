import os
import random
import numpy as np
import torch
import math
from torch.optim.lr_scheduler import LambdaLR


def set_seed(seed=42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.enabled = False
    os.environ['CUBLAS_WORKSPACE_CONFIG'] = ':4096:8'
    torch.use_deterministic_algorithms(True, warn_only=True)

def pad_mask(seq):
    seq = (seq == 0).float()
    return seq.unsqueeze(1).unsqueeze(2)

def warmup_scheduler(optimizer, warmup_steps, total_steps, min_factor=1e-5):
    def lr_lambda(current_step: int):
        if current_step < warmup_steps:
            return float(current_step) / float(max(1, warmup_steps))
        return max(
            min_factor,
            0.5 * (1 + math.cos(math.pi * (current_step - warmup_steps) / (total_steps - warmup_steps)))
        )
    return LambdaLR(optimizer, lr_lambda)

