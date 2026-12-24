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
    def __init__(self, layer: nn.ConvTranspose3d):
        super().__init__()
        if not isinstance(layer, nn.ConvTranspose3d):
            raise TypeError("Expected nn.ConvTranspose3d")
        if (layer.kernel_size != (4, 4, 4) or layer.stride != (2, 2, 2)
                or layer.padding != (1, 1, 1) or layer.output_padding != (0, 0, 0)
                or layer.dilation != (1, 1, 1) or layer.groups != 1):
            raise ValueError("Expected kernel=4, stride=2, padding=1, "
                             "output_padding=0, dilation=1, groups=1")

        # Along each axis, output 2*i + phase receives input i + offset
        # through the original kernel index 1 + phase - 2*offset.
        # Reversing the kernel lets us take every other tap in Conv3d order.
        kernel = layer.weight.transpose(0, 1).flip((2, 3, 4))
        phases = []
        for d, h, w in product(range(2), repeat=3):
            taps = kernel[:, :, d::2, h::2, w::2]
            # F.pad lists the width axis first.
            phases.append(F.pad(taps, (w, 1 - w, h, 1 - h, d, 1 - d)))
        self.register_buffer("weight", torch.stack(phases, dim=1).flatten(0, 1))
        bias = layer.bias.repeat_interleave(8) if layer.bias is not None else None
        self.register_buffer("bias", bias)
        self.out_channels = layer.out_channels

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        y = F.conv3d(x, self.weight, self.bias, padding=1)
        n, _, d, h, w = y.shape
        # Split each output channel's eight phases across all three axes.
        y = y.reshape(n, self.out_channels, 2, 2, 2, d, h, w)
        return y.permute(0, 1, 5, 2, 6, 3, 7, 4).reshape(
            n, self.out_channels, 2 * d, 2 * h, 2 * w
        )
