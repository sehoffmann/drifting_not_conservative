import torch
import numpy as np


def to_rgb(x: torch.Tensor, to_numpy: bool = True) -> np.ndarray:
    x = x.float()
    x = (x + 1) * 127.5
    x = x.clamp(0, 255).byte()
    if x.shape[1] == 1:
        x = x.repeat(1, 3, 1, 1)
    x = x.permute(0, 2, 3, 1)
    if to_numpy:
        return x.cpu().numpy()
    else:
        return x


def batched(arr: np.ndarray, batch_size: int):
    for i in range(0, len(arr), batch_size):
        yield arr[i:i+batch_size]
