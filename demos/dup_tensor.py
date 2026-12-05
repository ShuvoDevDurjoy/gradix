import numpy as np
from gradix.config import cp, GPU_AVAILABLE, DEVICE


def get_array_module(device="cpu"):
    if device == "cuda":
        if not GPU_AVAILABLE:
            raise RuntimeError("CuPy is not installed. Install cupy to use CUDA.")
        return cp
    if device != "cpu":
        raise ValueError(f"Unsupported device: {device}")
    return np


def to_numpy(array):
    if GPU_AVAILABLE and isinstance(array, cp.ndarray):
        return cp.asnumpy(array)
    return np.asarray(array)


class Tensor: 
    __array_priority__ = 1000


    def __init__(self, data, requires_grad = False, dtype = None, device = None, name = None): 
        if device is None: 
            device = DEVICE

        if device not in ("cpu", "cuda"): 
            raise ValueError("Device must be 'cpu' or 'cuda'")
        self.device = device
        self.xp = get_array_module(device)
        self.name = name
        self.requires_grad = requires_grad
        if isinstance(data, Tensor): 
            data = data.data
        if dtype is None: 
            self.data = self.xp.asarray(data)
        else: 
            self.data = self.xp.asarray(data, dtype = dtype)
        self.grad = None
        self._prevs = ()
        self._backward = lambda: None

    @property
    def shape(self): 
        return self.data.shape

    @property
    def ndim(self): 
        return self.data.ndim
    