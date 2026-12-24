"""Run from the repository root with python -B -m src.scripts.check_subpixel_output."""
from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import torch
from torch import nn

from src.models.subpixel_output import enable_subpixel_output


def make_codec(width, temporal, bias=True):
    codec = nn.Module()
    codec.decoder = nn.Module()
    out = nn.Module()
    out.conv = nn.ConvTranspose3d(
        width, 1, (4, 4, 4 if temporal else 1), stride=(2, 2, 2 if temporal else 1),
        padding=(1, 1, 1 if temporal else 0), bias=bias,
    )
    codec.decoder.blocks = nn.ModuleList([nn.Identity(), out])
    return codec.eval()


class TestSubpixelOutput(unittest.TestCase):
    @torch.no_grad()
    def test_repack_on_reload(self):
        codec = make_codec(2, True)
        enable_subpixel_output(codec)
        layer = codec.decoder.blocks[-1].conv
        x = torch.randn(1, 2, 3, 5, 4)
        packed = layer._packed
        layer(x)
        self.assertIs(layer._packed, packed)
        replacement = make_codec(2, True)
        codec.load_state_dict(replacement.state_dict(), strict=True)
        torch.testing.assert_close(layer(x), replacement.decoder.blocks[-1].conv(x))
        self.assertIsNot(layer._packed, packed)

    def test_benchmark_ema(self):
        from src.scripts.benchmark_decoder import load_weights

        raw = {"weight": torch.zeros(1, 1), "bias": torch.tensor([2.])}
        shadow = {"module.weight": torch.ones(1, 1)}
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "dit.pt"
            for checkpoint in (
                {"diffusion": raw, "ema_model": {**shadow, "module.bias": raw["bias"]}},
                {"model": raw, "ema": {"shadow": shadow}},
            ):
                torch.save(checkpoint, path)
                model = load_weights(nn.Linear(1, 1), path, "ema_model")
                torch.testing.assert_close(model(torch.ones(1, 1)), torch.tensor([[3.]]))
            torch.save({"model": raw, "ema": None}, path)
            model = load_weights(nn.Linear(1, 1), path, "ema_model")
            torch.testing.assert_close(model(torch.ones(1, 1)), torch.tensor([[2.]]))

    @torch.no_grad()
    def test_benchmark_scale(self):
        from src.scripts import benchmark_decoder

        codec = make_codec(8, True)
        inputs = []

        def decode(z):
            inputs.append(z.clone())
            return codec.decoder.blocks[-1].conv(z)

        codec.decode_stage_2_outputs = decode
        args = SimpleNamespace(device="cpu", precision="fp32", latent_shape=[2, 3, 4],
                               seed=42, runs=1, warmup=0, scale_factor=7.87)
        with patch.object(benchmark_decoder, "load_models", return_value=(codec, None, None)), redirect_stdout(StringIO()):
            benchmark_decoder.benchmark(args)
        expected = torch.randn(1, 8, 2, 3, 4, generator=torch.Generator().manual_seed(42)) / 7.87
        self.assertEqual(len(inputs), 2)
        for value in inputs:
            torch.testing.assert_close(value, expected, rtol=0, atol=0)

    @torch.no_grad()
    def test_codec_decode(self):
        from src.models.vqvae import VQVAE

        levels = 3
        codec = VQVAE(
            spatial_dims=3, in_channels=1, out_channels=1, num_channels=(4,) * levels,
            num_res_channels=(4,) * levels, num_res_layers=2,
            downsample_parameters=((2, 4, 1, 1),) * levels,
            upsample_parameters=((2, 4, 1, 1, 0),) * levels,
            num_embeddings=16, embedding_dim=4,
        ).eval()
        z = torch.randn(1, 4, 2, 3, 2)
        expected = codec.decode_stage_2_outputs(z)
        original = codec.state_dict()
        enable_subpixel_output(codec)
        codec.load_state_dict(original, strict=True)
        actual = codec.decode_stage_2_outputs(z)
        torch.testing.assert_close(actual, expected, rtol=1e-5, atol=1e-6)

    def test_equivalence(self):
        for width, temporal in ((128, True), (160, False)):
            for bias in (True, False):
                codec = make_codec(width, temporal, bias).double()
                block = codec.decoder.blocks[-1]
                native = block.conv
                state = codec.state_dict()
                rng = torch.get_rng_state()
                enable_subpixel_output(codec)
                self.assertTrue(torch.equal(rng, torch.get_rng_state()))
                self.assertIsInstance(block.conv, nn.ConvTranspose3d)
                self.assertIs(block.conv.weight, native.weight)
                self.assertIs(block.conv.bias, native.bias)
                self.assertEqual(set(codec.state_dict()), set(state))
                codec.load_state_dict(state, strict=True)
                first = block.conv
                enable_subpixel_output(codec)
                self.assertIs(block.conv, first)
                with torch.no_grad():
                    for shape in ((1, 1, 1), (2, 3, 5), (3, 2, 4)):
                        x = torch.randn(2, width, *shape, dtype=torch.float64)
                        expected = native(x)
                        actual = block.conv(x)
                        self.assertEqual(actual.size(-1), shape[-1] * (2 if temporal else 1))
                        torch.testing.assert_close(actual, expected, rtol=1e-11, atol=1e-11)
                    x = torch.zeros(27, width, 3, 3, 3, dtype=torch.float64)
                    x[:, 0] = torch.eye(27, dtype=x.dtype).view(27, 3, 3, 3)
                    torch.testing.assert_close(block.conv(x), native(x), rtol=0, atol=0)
                    native.weight.zero_()
                    torch.testing.assert_close(block.conv(x), native(x), rtol=0, atol=0)

    def test_native_fallback(self):
        codec = make_codec(2, False)
        block = codec.decoder.blocks[-1]
        native = block.conv
        enable_subpixel_output(codec)
        x = torch.randn(2, 2, 3, 4, 5, requires_grad=True)
        y = block.conv(x)
        torch.testing.assert_close(y, native(x), rtol=0, atol=0)
        y.sum().backward()
        self.assertIsNotNone(native.weight.grad)
        with torch.no_grad():
            size = [7, 9, 5]
            torch.testing.assert_close(block.conv(x, size), native(x, size), rtol=0, atol=0)
            codec.train()
            torch.testing.assert_close(block.conv(x), native(x), rtol=0, atol=0)

    def test_reject_unsupported(self):
        codec = make_codec(2, True)
        with self.assertRaises(ValueError):
            enable_subpixel_output(codec.train())
        block = codec.eval().decoder.blocks[-1]
        block.conv.output_padding = (1, 0, 0)
        before = block.conv
        with self.assertRaises(ValueError):
            enable_subpixel_output(codec)
        self.assertIs(block.conv, before)


if __name__ == "__main__":
    unittest.main()
