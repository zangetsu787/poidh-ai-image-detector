# -*- coding: utf-8 -*-
"""POIDH #323 — ONNX vs PyTorch drift check on the web-proxy val split.

Verifies the exported ONNX model against the original PyTorch model on the
deterministic web-proxy val pipeline (D3/ELSA-style re-encoding). Balanced
accuracy @ threshold 0.65 must match within `--tolerance-pp` percentage points.

Usage:
  env -u PYTHONPATH python3 G:\\poidh-ai-image-detector\\ml\\export_check.py \\
      --config configs/b1-baseline.yaml --checkpoint checkpoints/<run>_best.pt

Exit code 0 = drift within tolerance; 1 = drift exceeded; 2 = error.
"""
from __future__ import annotations

import argparse
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import dataset as ds  # noqa: E402


def parse_args():
    ap = argparse.ArgumentParser(description="ONNX vs PyTorch drift check on web-proxy val")
    ap.add_argument("--config", required=True)
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--onnx", default=None, help="explicit onnx path; default int8>fp16>fp32 in export dir")
    ap.add_argument("--max-images", type=int, default=500, help="cap web-proxy samples checked")
    ap.add_argument("--tolerance-pp", type=float, default=1.0, help="max balanced-acc drift in pp")
    ap.add_argument("--device", default="auto")
    return ap.parse_args()


def balanced_acc(probs, labels, threshold):
    pred = (probs >= threshold).astype(int)
    tp = int(((pred == 1) & (labels == 1)).sum())
    tn = int(((pred == 0) & (labels == 0)).sum())
    fn = int(((pred == 0) & (labels == 1)).sum())
    fp = int(((pred == 1) & (labels == 0)).sum())
    rec_fake = tp / max(1, tp + fn)
    rec_real = tn / max(1, tn + fp)
    return float(0.5 * (rec_fake + rec_real)), float(rec_fake), float(rec_real)


def main():
    import yaml
    import numpy as np
    import torch
    import timm
    import onnxruntime as ort

    args = parse_args()
    with open(args.config, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    ckpt = torch.load(args.checkpoint, map_location="cpu")
    run_id = ckpt.get("run_id", os.path.splitext(os.path.basename(args.checkpoint))[0])

    if args.onnx is None:
        export_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), "export", run_id)
        candidates = [os.path.join(export_dir, n) for n in
                      ("model_int8.onnx", "model_fp16.onnx", "model_fp32.onnx")]
        args.onnx = next((p for p in candidates if os.path.exists(p)), None)
        if args.onnx is None:
            print(f"no ONNX found in {export_dir}; run export.py first", file=sys.stderr)
            return 2
    print(f"onnx: {args.onnx}")

    device = torch.device("cuda" if torch.cuda.is_available() and args.device != "cpu" else "cpu")
    mname = cfg["model"]["name"]
    if mname.startswith("timm/"):
        mname = mname[5:]
    model = timm.create_model(mname, pretrained=False, num_classes=1)
    model.load_state_dict(ckpt["state_dict"])
    model.eval().to(device)
    img_size = int(cfg["model"].get("img_size", 224))
    threshold = float(cfg["threshold"])

    sess = ort.InferenceSession(args.onnx, providers=["CPUExecutionProvider"])
    inp_name = sess.get_inputs()[0].name

    root = cfg["data"]["root"]
    d = ds.ForensicsDataset(os.path.join(root, cfg["data"]["webproxy_csv"]), root,
                            webproxy=True, webproxy_seed=cfg["data"].get("webproxy_seed", 323),
                            max_samples=args.max_images)
    print(f"web-proxy val samples: {len(d)}")

    torch_probs, onnx_probs, labels = [], [], []
    for i in range(len(d)):
        x, y, _ = d[i]
        with torch.no_grad():
            logit = model(x.unsqueeze(0).to(device)).squeeze(1)
            tp = torch.sigmoid(logit.float()).item()
        op = sess.run(None, {inp_name: x.numpy()[None]})[0]
        # ORT output may be raw logit or sigmoid depending on export path
        if op.ndim == 2:
            op = op[0]
        if op.ndim == 1:
            op = float(op[0])
        elif op.ndim == 0:
            op = float(op)
        else:
            op = float(op.reshape(-1)[0])
        if op > 1.0 or op < 0.0:  # logit -> sigmoid
            op = 1.0 / (1.0 + np.exp(-op))
        torch_probs.append(tp)
        onnx_probs.append(op)
        labels.append(y)
        if (i + 1) % 100 == 0:
            print(f"  checked {i + 1}/{len(d)}")

    torch_probs = np.array(torch_probs)
    onnx_probs = np.array(onnx_probs)
    labels = np.array(labels)

    t_bacc, t_rf, t_rr = balanced_acc(torch_probs, labels, threshold)
    o_bacc, o_rf, o_rr = balanced_acc(onnx_probs, labels, threshold)
    drift_pp = abs(float(t_bacc) - float(o_bacc)) * 100.0
    maxdiff = float(np.max(np.abs(torch_probs - onnx_probs)))

    report = {
        "run_id": run_id,
        "onnx": args.onnx,
        "n_samples": len(labels),
        "threshold": threshold,
        "torch": {"bacc_thr": round(float(t_bacc), 5), "rec_fake": round(float(t_rf), 5), "rec_real": round(float(t_rr), 5)},
        "onnx": {"bacc_thr": round(float(o_bacc), 5), "rec_fake": round(float(o_rf), 5), "rec_real": round(float(o_rr), 5)},
        "drift_pp": round(drift_pp, 4),
        "max_abs_prob_diff": maxdiff,
        "tolerance_pp": args.tolerance_pp,
        "pass": bool(drift_pp <= args.tolerance_pp),
    }
    rep_path = os.path.join(os.path.dirname(args.onnx), "export-check-report.json")
    with open(rep_path, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2, sort_keys=True)
    print(json.dumps(report, indent=2, sort_keys=True))
    return 0 if report["pass"] else 1


if __name__ == "__main__":
    sys.exit(main())
