"""Paired LUNA16 benchmark. Run from the repository root, for example:

python -m src.scripts.benchmark_decoder --stage1_ckpt checkpoints/vqgan_luna.pth

Add --diff_ckpt checkpoints/voldit_xs_luna.pth for full 300-step sampling.
Without a checkpoint, run just the small CPU equivalence tests.
"""

import argparse
import math
from pathlib import Path
import statistics
import sys
import time

import torch
from torch import nn

ROOT = Path(__file__).resolve().parents[2]
if not __package__:
    sys.path.insert(0, str(ROOT))

from src.models.ema import inference_weights
from src.models.optimized_decoder import SubpixelConv3d


def check_equivalence():
    torch.manual_seed(0)
    for shape, channels, bias in [
        ((1, 4, 7, 9, 13), 1, True),
        ((2, 3, 5, 4, 3), 2, False),
        ((1, 2, 1, 1, 1), 3, True),
    ]:
        layer = nn.ConvTranspose3d(shape[1], channels, 4, 2, 1, bias=bias).double()
        x = torch.randn(shape, dtype=torch.float64)
        expected = layer(x)
        actual = SubpixelConv3d(layer)(x)
        torch.testing.assert_close(actual, expected, atol=1e-12, rtol=1e-12)
        print(f"FP64 {shape} -> {tuple(actual.shape)}: max error "
              f"{(expected - actual).abs().max().item():.3g}")


def load_weights(model, path, key):
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    if key == "ema_model":
        state = inference_weights(checkpoint)
        if checkpoint.get("latent_mean") is not None or checkpoint.get("latent_std") is not None:
            raise ValueError("This LUNA16 benchmark expects scalar latent scaling only")
    else:
        state = checkpoint.get(key, checkpoint.get("model", checkpoint))
        state = {k.removeprefix("module."): v for k, v in state.items()}
        # Training-only buffer in the released LUNA16 VQ-GAN checkpoint.
        state.pop("quantizer.quantizer.dead_code_counter", None)
    model.load_state_dict(state, strict=True)
    return model.eval().requires_grad_(False)


def load_models(args):
    import yaml
    from src.models.vqvae import VQVAE

    configs = ROOT / "configs"
    cfg = yaml.safe_load((configs / "stage1/vqgan_ds8.yaml").read_text())
    vq = load_weights(VQVAE(**cfg["stage1"]["params"]), args.stage1_ckpt, "state_dict")
    if not args.diff_ckpt:
        return vq, None, None

    from src.models.dit import DiT3D
    from src.models.ddpmscheduler import DDPMScheduler

    cfg = yaml.safe_load((configs / "transformer/dit_ds8_xs2.yaml").read_text())["dit"]
    dit = load_weights(DiT3D(**cfg["params"]), args.diff_ckpt, "ema_model")
    return vq, dit.to(args.device), DDPMScheduler(**cfg["scheduler"])


def benchmark(args):
    import numpy as np

    vq, dit, scheduler = load_models(args)
    block = vq.decoder.blocks[-1]
    original = block.conv
    optimized = SubpixelConv3d(original).to(args.device).eval()
    vq.to(args.device)
    cuda = args.device == "cuda"
    if cuda:
        print(torch.cuda.get_device_name(), "CUDA", torch.version.cuda,
              "cuDNN", torch.backends.cudnn.version())
    print(f"torch={torch.__version__} device={args.device} precision={args.precision} "
          f"latent={args.latent_shape} DDPM steps={300 if dit else 0} scale_factor={args.scale_factor}")

    def now():
        if cuda:
            torch.cuda.synchronize()
        return time.perf_counter()

    def run(seed):
        if cuda:
            torch.cuda.reset_peak_memory_stats()
        start = now()
        torch.manual_seed(seed)
        z = torch.randn(1, 8, *args.latent_shape, device=args.device)
        if dit is not None:
            scheduler.set_timesteps(300)
            with torch.autocast(args.device, enabled=args.precision == "fp16"):
                for t in scheduler.timesteps:
                    step = torch.full((1,), t, dtype=torch.long, device=args.device)
                    z, _ = scheduler.step(dit(z, t=step), t, z)
        z = z / args.scale_factor
        decode_start = now()
        if dit is not None:
            z = z.float().cpu()
            if cuda:
                torch.cuda.empty_cache()
            z = z.to(args.device)
        with torch.autocast(args.device, enabled=args.precision == "fp16"):
            output = vq.decode_stage_2_outputs(z).float()
        decode_end = now()
        raw = output.cpu()
        # Include transfer and HU conversion, excluding disk I/O.
        _ = ((np.clip(raw.numpy(), -1, 1) + 1.0) * 1000 - 1000).astype(np.int16)
        end = now()
        peak = torch.cuda.max_memory_allocated() / 2**30 if cuda else None
        return raw, z.cpu(), (decode_end - decode_start, end - start, peak)

    layers = {"original": original, "optimized": optimized}
    results = {name: [] for name in layers}
    errors = []
    for i in range(-args.warmup, args.runs):
        pair = {}
        for name in (list(layers) if i % 2 == 0 else list(reversed(layers))):
            block.conv = layers[name]
            output, latent, timing = run(args.seed + i)
            pair[name] = (output, latent)
            if i >= 0:
                results[name].append(timing)
                print(f"seed={args.seed + i} {name}: decode={timing[0]:.6f}s "
                      f"total={timing[1]:.6f}s", flush=True)
        a, za = pair["original"]
        b, zb = pair["optimized"]
        if not torch.equal(za, zb):
            raise RuntimeError("Paired latents differ. Check sampler determinism.")
        diff = (a - b).abs()
        limit = 2e-3 if args.precision == "fp16" else 1e-4
        max_error = diff.max().item()
        if not 0 <= max_error <= limit:
            raise RuntimeError(f"Output mismatch at seed {args.seed + i}: {max_error}")
        if i >= 0:
            errors.append((diff.mean().item() * 1000, max_error * 1000))

    for name, samples in results.items():
        if cuda:
            print(f"{name} peak allocated: {max(s[2] for s in samples):.3f} GiB")
    for j, stage in enumerate(["decode", "end-to-end" if dit else "decoder + transfer + HU"]):
        a, b = (statistics.mean(s[j] for s in samples) for samples in results.values())
        print(f"{stage}: {a:.6f}s -> {b:.6f}s ({a / b:.3f}x)")
    print(f"Before clipping: MAE={statistics.mean(e[0] for e in errors):.6g} HU, "
          f"max={max(e[1] for e in errors):.6g} HU")


@torch.no_grad()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage1_ckpt", type=Path)
    parser.add_argument("--diff_ckpt", type=Path)
    parser.add_argument("--device", choices=["cpu", "cuda"],
                        default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--precision", choices=["fp16", "fp32"])
    parser.add_argument("--scale_factor", type=float, default=7.87,
                        help="Divide latents by this factor before decoding (LUNA16 ds8: 7.87)")
    parser.add_argument("--latent_shape", type=int, nargs=3, default=[64, 64, 32])
    parser.add_argument("--runs", type=int, default=3)
    parser.add_argument("--warmup", type=int, default=1)
    parser.add_argument("--seed", type=int, default=621220)
    args = parser.parse_args()
    if not math.isfinite(args.scale_factor) or args.scale_factor <= 0:
        parser.error("--scale_factor must be finite and positive")
    if args.runs < 1 or args.warmup < 0 or min(args.latent_shape) < 1:
        parser.error("Use positive dimensions and runs, and nonnegative warmup.")
    if args.diff_ckpt and (not args.stage1_ckpt or args.latent_shape != [64, 64, 32]):
        parser.error("XS/2 sampling requires --stage1_ckpt and latent shape 64 64 32.")
    args.precision = args.precision or ("fp16" if args.device == "cuda" else "fp32")
    if args.device == "cpu" and args.precision == "fp16":
        parser.error("Use fp32 on CPU.")
    check_equivalence()
    if args.stage1_ckpt:
        benchmark(args)


if __name__ == "__main__":
    main()
