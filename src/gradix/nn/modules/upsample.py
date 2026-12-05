import numpy as np

from gradix.nn.functional import repeat
from gradix.nn.modules.module import Module
from gradix.tensor import Tensor


class Upsample(Module):
    def __init__(self, scale_factor: int = 1, mode="nearest"):
        super().__init__()
        if not isinstance(scale_factor, int) or isinstance(scale_factor, bool) or scale_factor <= 0:
            raise ValueError("scale_factor must be a positive integer")
        if mode not in ("nearest", "uniform"):
            raise ValueError("mode must be 'nearest' or 'uniform'")
        self.scale_factor = scale_factor
        self.mode = mode

    def _nearest_interpolate(self, x):
        batch, channels, height, width = x.shape
        scale = self.scale_factor
        return repeat(x, 1, 1, scale, scale).reshape(
            batch, channels, height * scale, width * scale
        )

    def _uniform_interpolate(self, x):
        batch, channels, height, width = x.shape
        scale = self.scale_factor
        out_height, out_width = height * scale, width * scale

        source_y = (np.arange(out_height) + 0.5) / scale - 0.5
        source_x = (np.arange(out_width) + 0.5) / scale - 0.5
        y0 = np.floor(source_y).astype(np.intp)
        x0 = np.floor(source_x).astype(np.intp)
        wy = source_y - y0
        wx = source_x - x0
        y1 = y0 + 1
        x1 = x0 + 1
        y0 = np.clip(y0, 0, height - 1)
        y1 = np.clip(y1, 0, height - 1)
        x0 = np.clip(x0, 0, width - 1)
        x1 = np.clip(x1, 0, width - 1)

        batch_idx, channel_idx, out_y, out_x = np.meshgrid(
            np.arange(batch),
            np.arange(channels),
            np.arange(out_height),
            np.arange(out_width),
            indexing="ij",
        )
        base = (batch_idx * channels + channel_idx) * height * width
        top_left_idx = base + y0[out_y] * width + x0[out_x]
        top_right_idx = base + y0[out_y] * width + x1[out_x]
        bottom_left_idx = base + y1[out_y] * width + x0[out_x]
        bottom_right_idx = base + y1[out_y] * width + x1[out_x]

        top_left = x.gather(top_left_idx)
        top_right = x.gather(top_right_idx)
        bottom_left = x.gather(bottom_left_idx)
        bottom_right = x.gather(bottom_right_idx)

        weight_dtype = x.data.dtype if np.issubdtype(x.data.dtype, np.floating) else np.float32
        wx = Tensor(wx.reshape(1, 1, 1, out_width), device=x.device, dtype=weight_dtype)
        wy = Tensor(wy.reshape(1, 1, out_height, 1), device=x.device, dtype=weight_dtype)
        top = top_left * (1 - wx) + top_right * wx
        bottom = bottom_left * (1 - wx) + bottom_right * wx
        return top * (1 - wy) + bottom * wy

    def forward(self, x):
        if not isinstance(x, Tensor) or x.ndim != 4:
            raise ValueError("Upsample expects a Tensor shaped (batch, channels, height, width)")
        if self.mode == "nearest":
            return self._nearest_interpolate(x)
        return self._uniform_interpolate(x)
