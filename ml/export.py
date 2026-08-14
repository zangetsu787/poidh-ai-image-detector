# -*- coding: utf-8 -*-
"""POIDH #323 — ONNX export (fp32 -> fp16 -> int8 dynamic-quantized) + size report.

Usage:
  env -u PYTHONPATH python3 G:\\poidh-ai-image-detector\\ml\\export.py \
      --config configs/b1-baseline.yaml --checkpoint checkpoints/<run>_best.pt

Writes ml/export/<run_id>/{model_fp32.onnx, model_fp16.onnx, model_int8.onnx} and
ml/export/<run_id>/export-report.json (sizes, <=60 MB deployment check).
"""
from __future__ import annotations

import argparse
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

SIZE_LIMIT_MB = 60


def parse_args():
    ap = argparse.ArgumentParser(description="Export trained POIDH model to ONNX (fp32/fp16/int8)")
    ap.add_argument("--config", required=True, help="YAML config used for training")
    ap.add_argument("--checkpoint", required=True, help=".pt checkpoint (train.py output)")
    ap.add_argument("--outdir", default=None, help="export dir (default ml/export/<run_id>)")
    ap.add_argument("--opset", type=int, default=17)
    return ap.parse_args()


def main():
    import yaml
    import torch
    import timm

    args = parse_args()
    with open(args.config, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    # weights_only=False: our own trusted checkpoint contains numpy scalars in
    # the metrics dict; torch 2.12's weights_only default rejects them.
    ckpt = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    run_id = ckpt.get("run_id", os.path.splitext(os.path.basename(args.checkpoint))[0])
    if args.outdir is None:
        outdir = os.path.join(os.path.dirname(os.path.abspath(__file__)), "export", run_id)
    else:
        outdir = args.outdir
    os.makedirs(outdir, exist_ok=True)

    mname = cfg["model"]["name"]
    if mname.startswith("timm/"):
        mname = mname[5:]
    model = timm.create_model(mname, pretrained=False, num_classes=1)
    model.load_state_dict(ckpt["state_dict"])
    model.eval()
    img_size = int(cfg["model"].get("img_size", 224))
    # Fixed batch-1 export: the Chrome extension runs single-image inference and
    # fixed shapes keep ONNX shape inference (and int8 quantization) deterministic.
    dummy = torch.randn(1, 3, img_size, img_size)

    # --- fp32 ------------------------------------------------------------------
    fp32_path = os.path.join(outdir, "model_fp32.onnx")
    # dynamo=False -> legacy TorchScript exporter: emits a graph that ORT shape
    # inference / dynamic quantization handles reliably (dynamo graphs can carry
    # shape inconsistencies that break quantize_dynamic's strict shape inference).
    torch.onnx.export(model, dummy, fp32_path, input_names=["input"],
                      output_names=["output"], opset_version=args.opset, dynamo=False)
    print(f"fp32 exported: {fp32_path}")

    # --- fp16 ------------------------------------------------------------------
    fp16_path = os.path.join(outdir, "model_fp16.onnx")
    model_h = model.half()
    torch.onnx.export(model_h, dummy.half(), fp16_path, input_names=["input"],
                      output_names=["output"], opset_version=args.opset, dynamo=False)
    model_h.float()
    print(f"fp16 exported: {fp16_path}")

    # --- int8 (dynamic quantization via onnxruntime.quantization) --------------
    int8_path = os.path.join(outdir, "model_int8.onnx")
    try:
        from onnxruntime.quantization import QuantType, quantize_dynamic
        quantize_dynamic(fp32_path, int8_path, weight_type=QuantType.QUInt8,
                         op_types_to_quantize=["Conv", "MatMul", "Gemm", "Attention", "Add"])
        print(f"int8 exported: {int8_path}")
    except Exception as e:  # some ops may not quantize cleanly
        print(f"int8 quantization failed: {e} — keeping fp32/fp16 only")
        int8_path = None

    sizes = {}
    for tag, p in [("fp32", fp32_path), ("fp16", fp16_path), ("int8", int8_path)]:
        if p and os.path.exists(p):
            sizes[tag] = {"path": os.path.relpath(p, outdir), "size_mb": round(os.path.getsize(p) / 1e6, 3)}
    deploy_mb = sizes.get("int8", sizes.get("fp16", sizes.get("fp32"))).get("size_mb", 0)
    report = {
        "run_id": run_id,
        "config": os.path.basename(args.config),
        "checkpoint": os.path.basename(args.checkpoint),
        "model": cfg["model"]["name"],
        "img_size": img_size,
        "files": sizes,
        "deployment_size_mb": deploy_mb,
        "size_limit_mb": SIZE_LIMIT_MB,
        "within_limit": deploy_mb <= SIZE_LIMIT_MB,
    }
    rep_path = os.path.join(outdir, "export-report.json")
    with open(rep_path, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2, sort_keys=True)
    print(json.dumps(report, indent=2, sort_keys=True))
    if not report["within_limit"]:
        print(f"WARNING: deployment artifact {deploy_mb} MB exceeds {SIZE_LIMIT_MB} MB limit")
        sys.exit(2)
    return 0


if __name__ == "__main__":
    sys.exit(main())
