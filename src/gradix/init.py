import numpy as np
from gradix import DEVICE
from gradix.utils import _get_fan_in_and_fan_out, _validate_int_tuple
from gradix import Tensor

def uniform(shape, left_bound = 0.0, right_bound = 1.0, dtype = np.float32, device = DEVICE): 
    return Tensor(np.random.uniform(left_bound, right_bound, size=shape).astype(dtype), device = device)

def kaiming_uniform(shape, a = np.sqrt(5.0), device = DEVICE):
    fan_in, _ = _get_fan_in_and_fan_out(shape)
    gain = np.sqrt(2.0 / (1.0 + a ** 2))

    std = gain / np.sqrt(fan_in)

    weight_bound  = np.sqrt(3.0) * std

    return uniform(shape, -weight_bound, weight_bound, device = device)

def zeros(*dims, device = DEVICE): 
    return Tensor(np.zeros(dims), device = device)


__all__ = [
    "kaiming_uniform", 
    "uniform", 
    "zeros"
]