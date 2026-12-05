from gradix.tensor import Tensor
import numpy as np

from gradix.nn.modules.module import Module
from gradix.init import _get_fan_in_and_fan_out, kaiming_uniform, uniform
from gradix.nn import functional as F
from gradix import DEVICE


class Conv2D(Module): 
    def __init__(self, in_channels, out_channels, kernel, stride = 1, padding = 0, use_bias = False, device=DEVICE):
        super().__init__()

        for name, value in (("in_channels", in_channels), ("out_channels", out_channels), ("kernel", kernel), ("stride", stride)):
            if not isinstance(value, int) or isinstance(value, bool) or value <= 0:
                raise ValueError(f"{name} must be a positive integer")
        if not isinstance(padding, int) or isinstance(padding, bool) or padding < 0:
            raise ValueError("padding must be a non-negative integer")
        
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.kernel = kernel
        self.stride = stride
        self.padding = padding
        self.bias = None
        self.weight = kaiming_uniform(
            (out_channels, in_channels, kernel, kernel),
            np.sqrt(5.0),
            device=device,
            requires_grad=True,
            dtype=np.float32,
        )
        if use_bias: 
            fan_in, _ = _get_fan_in_and_fan_out(self.weight.shape)
            bound = (1.0 / np.sqrt(fan_in)) if fan_in > 0 else 0
            self.bias = uniform(
                (self.out_channels,),
                -bound,
                bound,
                device=device,
                requires_grad=True,
                dtype=np.float32,
            )

    def parameters(self): 
        return [self.weight] if self.bias is None else [self.weight, self.bias]

    def forward(self, x): 
        if not isinstance(x, Tensor) or x.ndim != 4:
            shape = getattr(x, "shape", None)
            raise ValueError(f'Conv2D expects a tensor of shape (batch, channel, height, width), got {shape}')
        if x.device != self.weight.device:
            raise ValueError("input and Conv2D parameters must be on the same device")
        
        batch_size, in_channels, height, width = x.shape

        if in_channels != self.in_channels: 
            raise ValueError(f'Expected {self.in_channels} input channels but received: {in_channels}')


        output_height = (height + 2 * self.padding - self.kernel) // self.stride + 1
        output_width = (width + 2 * self.padding - self.kernel) // self.stride + 1

        flattened_weight = self.weight.reshape(self.out_channels, -1)
        patches = F.im2td(x, self.kernel, self.stride, self.padding)

        product = patches @ flattened_weight.T

        output = product.reshape(batch_size, output_height, output_width, self.out_channels).transpose(0, 3, 1, 2)

        if self.bias is not None: 
            output = output + self.bias.reshape(1, self.out_channels, 1, 1)
        
        return output
