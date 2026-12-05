from gradix.nn.modules.module import Module
from gradix.init import kaiming_uniform, uniform, _get_fan_in_and_fan_out
from gradix import DEVICE
import numpy as np
from gradix.tensor import Tensor

class Linear(Module): 
    def __init__(self, in_features, out_features, bias = False, device=DEVICE):
        super().__init__()
        for name, value in (("in_features", in_features), ("out_features", out_features)):
            if not isinstance(value, int) or isinstance(value, bool) or value <= 0:
                raise ValueError(f"{name} must be a positive integer")
        self.shape = (out_features, in_features)
        self.weights = kaiming_uniform(
            self.shape,
            np.sqrt(5.0),
            device=device,
            requires_grad=True,
            dtype=np.float32,
        )
        self.bias = None
        if bias: 
            fan_in, _ = _get_fan_in_and_fan_out(self.shape)
            bound = 1 / np.sqrt(fan_in) if fan_in > 0 else 0
            self.bias = uniform(
                (out_features,),
                -bound,
                bound,
                device=device,
                requires_grad=True,
                dtype=np.float32,
            )

    def parameters(self): 
        if self.bias is not None: 
            return [self.weights, self.bias]
        return [self.weights]

    def forward(self, x): 
        if not isinstance(x, Tensor) or x.ndim < 1:
            raise ValueError("Linear expects a Tensor with at least one dimension")
        if x.device != self.weights.device:
            raise ValueError("input and Linear parameters must be on the same device")
        if x.shape[-1] != self.shape[1]:
            raise ValueError(f"Expected the last input dimension to be {self.shape[1]}, got {x.shape[-1]}")
        out = x @ self.weights.T
        if self.bias is not None: 
            out = out + self.bias
        return out
