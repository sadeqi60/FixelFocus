#!/usr/bin/env python3
"""
Fold official Harvard Martinos SynthMorph v3 deformable hypernetwork weights
(`synthmorph.deform.3.h5`, 3.5 GB) at smoothness regularization lambda = 0.5
into a compact, WebGPU-native FP16 3D UNet ONNX model (~53 MB).

Architecture matches `voxelmorph.networks.HyperVxmJoint` (`skip_affine=True`):
  - Input:  `images`  float32 [1, 2, D, H, W]  (moving, fixed at 2 mm isotropic LIA, [0, 1])
  - Output: `svf`     float32 [1, 3, D, H, W]  (stationary velocity field in 2 mm voxel units)
  - Internal weights & activations run in FP16 for 2x faster WebGPU execution and 50% VRAM.
  - Dynamic spatial axes (D, H, W divisible by 16; e.g. 48^3 or 64^3).

Usage:
  uv run --with h5py --with numpy --with torch --with onnx --with onnxruntime ^
      python tools/export_synthmorph_onnx.py ^
      --h5 synthmorph.deform.3.h5 ^
      --out focus_fixel_app/models/synthmorph_fp16.onnx ^
      --hyper 0.5
"""

import argparse
import os
import time
import h5py
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import onnx


def eval_hypernetwork(h5: h5py.File, hyper_lambda: float) -> np.ndarray:
    """Evaluate the 4-layer ReLU MLP hypernetwork at scalar smoothness `hyper_lambda`."""
    h = np.array([hyper_lambda], dtype=np.float32)
    for name in ["dense", "dense_1", "dense_2", "dense_3"]:
        w = h5[f"{name}/{name}/kernel:0"][:]
        b = h5[f"{name}/{name}/bias:0"][:]
        h = np.maximum(0.0, h @ w + b)
    return h  # shape (32,)


def fold_hyper_conv(h5: h5py.File, layer_name: str, h: np.ndarray, c_in: int, c_out: int):
    """Fold a HyperConvFromDense layer at `h` -> PyTorch Conv3d (weight, bias)."""
    grp = h5[f"{layer_name}/{layer_name}"]
    wk = grp["hyperkernel_kernel:0"][:]  # (32, 27 * c_in * c_out)
    bk = grp["hyperkernel_bias:0"][:]    # (27 * c_in * c_out,)
    wb = grp["hyperbias_kernel:0"][:]    # (32, c_out)
    bb = grp["hyperbias_bias:0"][:]      # (c_out,)

    k_flat = h @ wk + bk
    b_vec = h @ wb + bb

    # Keras Conv3D kernel layout: (kD, kH, kW, c_in, c_out) -> PyTorch: (c_out, c_in, kD, kH, kW)
    k_keras = k_flat.reshape(3, 3, 3, c_in, c_out)
    k_torch = np.transpose(k_keras, (4, 3, 0, 1, 2)).copy()
    return k_torch.astype(np.float32), b_vec.astype(np.float32)


class SynthMorphDeformUNetFP16(nn.Module):
    """
    Exact folded `model_def` from `HyperVxmJoint` (`enc_nf=[256]*4`, `dec_nf=[256]*4`, `add_nf=[256]*4`).
    Accepts float32 [1, 2, D, H, W], computes internally in float16, returns float32 [1, 3, D, H, W].
    """

    def __init__(self):
        super().__init__()
        self.enc0 = nn.Conv3d(2, 256, 3, padding=1)
        self.enc1 = nn.Conv3d(256, 256, 3, padding=1)
        self.enc2 = nn.Conv3d(256, 256, 3, padding=1)
        self.enc3 = nn.Conv3d(256, 256, 3, padding=1)

        self.dec0 = nn.Conv3d(256, 256, 3, padding=1)
        self.dec1 = nn.Conv3d(512, 256, 3, padding=1)
        self.dec2 = nn.Conv3d(512, 256, 3, padding=1)
        self.dec3 = nn.Conv3d(512, 256, 3, padding=1)

        self.add0 = nn.Conv3d(512, 256, 3, padding=1)
        self.add1 = nn.Conv3d(256, 256, 3, padding=1)
        self.add2 = nn.Conv3d(256, 256, 3, padding=1)
        self.add3 = nn.Conv3d(256, 256, 3, padding=1)

        self.svf = nn.Conv3d(256, 3, 3, padding=1)

        self.act = nn.LeakyReLU(0.2, inplace=False)
        self.pool = nn.MaxPool3d(2, stride=2)

    def forward(self, images: torch.Tensor) -> torch.Tensor:
        x = images.to(torch.float16)

        e0 = self.act(self.enc0(x))
        x = self.pool(e0)
        e1 = self.act(self.enc1(x))
        x = self.pool(e1)
        e2 = self.act(self.enc2(x))
        x = self.pool(e2)
        e3 = self.act(self.enc3(x))
        x = self.pool(e3)

        x = self.act(self.dec0(x))
        x = torch.cat([F.interpolate(x, scale_factor=2.0, mode="nearest"), e3], dim=1)
        x = self.act(self.dec1(x))
        x = torch.cat([F.interpolate(x, scale_factor=2.0, mode="nearest"), e2], dim=1)
        x = self.act(self.dec2(x))
        x = torch.cat([F.interpolate(x, scale_factor=2.0, mode="nearest"), e1], dim=1)
        x = self.act(self.dec3(x))
        x = torch.cat([F.interpolate(x, scale_factor=2.0, mode="nearest"), e0], dim=1)

        x = self.act(self.add0(x))
        x = self.act(self.add1(x))
        x = self.act(self.add2(x))
        x = self.act(self.add3(x))

        out = self.svf(x)
        return out.to(torch.float32)


LAYER_MAP = [
    ("enc0", "hyper_conv_from_dense", 2, 256),
    ("enc1", "hyper_conv_from_dense_1", 256, 256),
    ("enc2", "hyper_conv_from_dense_2", 256, 256),
    ("enc3", "hyper_conv_from_dense_3", 256, 256),
    ("dec0", "hyper_conv_from_dense_4", 256, 256),
    ("dec1", "hyper_conv_from_dense_5", 512, 256),
    ("dec2", "hyper_conv_from_dense_6", 512, 256),
    ("dec3", "hyper_conv_from_dense_7", 512, 256),
    ("add0", "hyper_conv_from_dense_8", 512, 256),
    ("add1", "hyper_conv_from_dense_9", 256, 256),
    ("add2", "hyper_conv_from_dense_10", 256, 256),
    ("add3", "hyper_conv_from_dense_11", 256, 256),
    ("svf", "hyper_conv_from_dense_12", 256, 3),
]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--h5", required=True, help="Path to synthmorph.deform.3.h5")
    ap.add_argument("--out", required=True, help="Output FP16 .onnx path")
    ap.add_argument("--hyper", type=float, default=0.5, help="Smoothness lambda (default 0.5)")
    args = ap.parse_args()

    t0 = time.time()
    print(f"Loading & folding {args.h5} at lambda={args.hyper}...")
    model = SynthMorphDeformUNetFP16()

    with h5py.File(args.h5, "r") as h5:
        h = eval_hypernetwork(h5, args.hyper)
        print(f"Hypernetwork latent norm={np.linalg.norm(h):.4f}, active={np.count_nonzero(h)}/32")
        for attr_name, h5_name, c_in, c_out in LAYER_MAP:
            w, b = fold_hyper_conv(h5, h5_name, h, c_in, c_out)
            layer = getattr(model, attr_name)
            with torch.no_grad():
                layer.weight.copy_(torch.from_numpy(w))
                layer.bias.copy_(torch.from_numpy(b))
            print(f"  Folded {attr_name:4s} <- {h5_name:24s} | w={tuple(w.shape)} range=[{w.min():.3f}, {w.max():.3f}]")

    # Convert all Conv3d weights/biases to float16
    model.half()
    model.eval()

    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    dummy = torch.zeros(1, 2, 48, 48, 48, dtype=torch.float32)

    print(f"Exporting ONNX (opset 17, dynamic spatial axes) -> {args.out}...")
    torch.onnx.export(
        model,
        dummy,
        args.out,
        input_names=["images"],
        output_names=["svf"],
        dynamic_axes={
            "images": {2: "D", 3: "H", 4: "W"},
            "svf": {2: "D", 3: "H", 4: "W"},
        },
        opset_version=17,
        do_constant_folding=True,
        dynamo=False,
    )

    # Verify ONNX graph validity & single-file packaging
    onnx_model = onnx.load(args.out)
    onnx.checker.check_model(onnx_model)
    size_mb = os.path.getsize(args.out) / (1024 * 1024)
    print(f"Export complete in {time.time() - t0:.1f}s | {args.out} ({size_mb:.2f} MB)")


if __name__ == "__main__":
    main()
