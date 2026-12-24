"""Subpixel decoding proposed by @Absurdaaa in https://github.com/Cardio-AI/voldit/issues/4."""

import torch
from torch import nn

from .optimized_decoder import SubpixelConv3d


class _SubpixelOutput(nn.ConvTranspose3d):
    def __init__(self, layer):
        super().__init__(layer.in_channels, layer.out_channels, layer.kernel_size, layer.stride,
                         layer.padding, bias=layer.bias is not None, device="meta")
        self.weight = layer.weight
        self.bias = layer.bias
        self._packed = SubpixelConv3d(layer, persistent=False)
        self._source = self._signature()
        self.eval()

    def _signature(self):
        params = (self.weight,) if self.bias is None else (self.weight, self.bias)
        if any(t.is_inference() for t in params):
            return None
        return tuple((id(t), t._version, t.device, t.dtype) for t in params)

    def forward(self, x, output_size=None):
        if self.training or torch.is_grad_enabled() or output_size is not None or x.ndim != 5:
            return super().forward(x, output_size)
        source = self._signature()
        if source is None or source != self._source:
            self._packed = SubpixelConv3d(self, persistent=False).eval()
            self._source = source
        return self._packed(x)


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
    block.conv = _SubpixelOutput(layer)
    return codec
