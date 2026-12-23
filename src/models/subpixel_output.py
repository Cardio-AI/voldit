"""Subpixel decoding proposed by @Absurdaaa in https://github.com/Cardio-AI/voldit/issues/4."""

from itertools import product

import torch
from torch import nn
from torch.nn import functional as F


def _indices(stride):
    width = 4 if stride[-1] == 2 else 1
    zero = 16 * width
    indices = []
    for phase in product(*(range(s) for s in stride)):
        for offset in product(*(range(3 if s == 2 else 1) for s in stride)):
            i, j, k = (3 + p - 2 * u if s == 2 else 0
                       for p, u, s in zip(phase, offset, stride))
            inside = 0 <= i < 4 and 0 <= j < 4 and 0 <= k < width
            indices.append((i * 4 + j) * width + k if inside else zero)
    return indices


class _SubpixelOutput(nn.ConvTranspose3d):
    def __init__(self, layer):
        super().__init__(layer.in_channels, 1, layer.kernel_size, layer.stride,
                         layer.padding, bias=layer.bias is not None, device="meta")
        self.weight = layer.weight
        self.bias = layer.bias
        self.register_buffer(
            "_indices", torch.tensor(_indices(self.stride), device=self.weight.device),
            persistent=False,
        )
        self.eval()

    def forward(self, x, output_size=None):
        if self.training or torch.is_grad_enabled() or output_size is not None or x.ndim != 5:
            return super().forward(x, output_size)
        t = self.stride[-1]
        phases = 4 * t
        flat = F.pad(self.weight.flatten(1), (0, 1))
        weight = flat.index_select(1, self._indices).reshape(
            self.in_channels, phases, 3, 3, 2 * t - 1
        ).transpose(0, 1).contiguous()
        bias = None if self.bias is None else self.bias.expand(phases).contiguous()
        y = F.conv3d(x, weight, bias, padding=self.padding)
        n, _, a, b, c = y.shape
        y = y.reshape(n, 1, 2, 2, t, a, b, c)
        return y.permute(0, 1, 5, 2, 6, 3, 7, 4).reshape(n, 1, 2 * a, 2 * b, t * c)


def enable_subpixel_output(codec):
    """Call after loading a codec in eval mode. Only the output convolution changes."""
    block = codec.decoder.blocks[-1]
    layer = getattr(block, "conv", None)
    if isinstance(layer, _SubpixelOutput):
        return codec
    if type(layer) is not nn.ConvTranspose3d:
        raise ValueError("Expected a final MONAI block with a ConvTranspose3d output")
    if codec.training or layer.training:
        raise ValueError("Load the codec and call eval() before enabling subpixel decoding")
    geometry = (layer.kernel_size, layer.stride, layer.padding)
    if (geometry not in (((4, 4, 4), (2, 2, 2), (1, 1, 1)),
                         ((4, 4, 1), (2, 2, 1), (1, 1, 0)))
            or layer.out_channels != 1 or layer.groups != 1 or layer.dilation != (1, 1, 1)
            or layer.output_padding != (0, 0, 0) or layer.padding_mode != "zeros"):
        raise ValueError("Unsupported output convolution for subpixel decoding")
    block.conv = _SubpixelOutput(layer)
    return codec
