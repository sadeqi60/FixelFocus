"""Export SynthMorph weights to FP16 ONNX for optional WebGPU inference in Focus on Fixel.

Usage (requires TensorFlow + tf2onnx + onnxconverter-common):
    pip install tensorflow tf2onnx onnx onnxconverter-common
    python tools/export_synthmorph_onnx.py --saved-model /path/to/synthmorph_savedmodel --out synthmorph_fp16.onnx

Once exported, load `synthmorph_fp16.onnx` in the `Patient` tab of Focus on Fixel
to run WebGPU-accelerated deep-learning registration directly in the browser.
"""

from __future__ import annotations

import argparse
from pathlib import Path


def main() -> None:
    parser = argparse.ArgumentParser(description="Convert SynthMorph SavedModel to FP16 ONNX for WebGPU.")
    parser.add_argument("--saved-model", required=True, help="Path to TensorFlow SavedModel directory")
    parser.add_argument("--out", default="synthmorph_fp16.onnx", help="Output FP16 ONNX path")
    parser.add_argument("--opset", type=int, default=17, help="ONNX opset version (default: 17)")
    args = parser.parse_args()

    import onnx
    import tf2onnx
    from onnxconverter_common import float16

    fp32_path = Path(args.out).with_suffix(".fp32.onnx")
    tf2onnx.convert.from_saved_model(
        args.saved_model,
        output_path=str(fp32_path),
        opset=args.opset,
    )
    model_fp32 = onnx.load(str(fp32_path))
    model_fp16 = float16.convert_float_to_float16(model_fp32, keep_io_types=True)
    onnx.save(model_fp16, args.out)
    fp32_path.unlink(missing_ok=True)
    print(f"Exported WebGPU-ready FP16 ONNX model to {args.out}")


if __name__ == "__main__":
    main()
