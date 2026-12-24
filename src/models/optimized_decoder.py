"""Inference-only sub-pixel equivalent of the LUNA16 decoder's final layer."""

from itertools import product

import torch
from torch import nn
from torch.nn import functional as F


class SubpixelConv3d(nn.Module):
    """Snapshot a loaded ConvTranspose3d(k=4, s=2, p=1) for inference.

    The converted weights are buffers. Convert once after loading the original
    checkpoint and rebuild the snapshot if the source weights change.
    """

    @torch.no_grad()
    def __init__(self, layer: nn.ConvTranspose3d, *, persistent=True):
        super().__init__()
        if not isinstance(layer, nn.ConvTranspose3d):
            raise TypeError("Expected nn.ConvTranspose3d")
        geometry = (layer.kernel_size, layer.stride, layer.padding)
        if (geometry not in (((4, 4, 4), (2, 2, 2), (1, 1, 1)),
                             ((4, 4, 1), (2, 2, 1), (1, 1, 0)))
                or layer.output_padding != (0, 0, 0) or layer.padding_mode != "zeros"
                or layer.dilation != (1, 1, 1) or layer.groups != 1):
            raise ValueError("Unsupported output convolution for subpixel decoding")
        self.padding = layer.padding
        self.last_stride = layer.stride[-1]

        # Along each axis, output 2*i + phase receives input i + offset
        # through the original kernel index 1 + phase - 2*offset.
        # Reversing the kernel lets us take every other tap in Conv3d order.
        kernel = layer.weight.transpose(0, 1).flip((2, 3, 4))
        phases = []
        for d, h, w in product(range(2), range(2), range(self.last_stride)):
            taps = kernel[:, :, d::2, h::2, w::self.last_stride]
            # F.pad lists the width axis first.
            phases.append(F.pad(taps, (w, self.last_stride - 1 - w, h, 1 - h, d, 1 - d)))
        self.register_buffer("weight", torch.stack(phases, dim=1).flatten(0, 1), persistent=persistent)
        bias = layer.bias.repeat_interleave(len(phases)) if layer.bias is not None else None
        self.register_buffer("bias", bias, persistent=persistent)
        self.out_channels = layer.out_channels

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        y = F.conv3d(x, self.weight, self.bias, padding=self.padding)
        n, _, d, h, w = y.shape
        y = y.reshape(n, self.out_channels, 2, 2, self.last_stride, d, h, w)
        return y.permute(0, 1, 5, 2, 6, 3, 7, 4).reshape(
            n, self.out_channels, 2 * d, 2 * h, self.last_stride * w
        )
