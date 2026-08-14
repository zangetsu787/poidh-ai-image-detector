# -*- coding: utf-8 -*-
"""POIDH #323 — fp32 torch-vs-ORT drift check for the exported swin-t ONNX.

Runs the original PyTorch swin-t checkpoint and the exported model_fp32.onnx on a
STRATIFIED ~200-image webproxy_val sample (100 fake + 100 real, seed 42; the raw
manifest is fake-ordered so a naive first-N sample would contain zero real images)
and reports the max absolute probability difference plus balanced accuracy @ 0.65.

We pin model_fp32.onnx (NOT int8 — known garbage; fp16 won't run in ORT-WASM).

Usage:
  env -u PYTHONPATH python3 G:\\poidh-ai-image-detector\\ml\\drift_swin.py
"""
from __future__ import annotations

import json
import os
import random
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import dataset as ds  # noqa: E402

import numpy as np
import torch
import timm
import onnxruntime as ort
import yaml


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
    HERE = os.path.dirname(os.path.abspath(__file__))
    cfg = yaml.safe_load(open(os.path.join(HERE, "configs", "swin-t.yaml"), encoding="utf-8"))
    ckpt = torch.load(os.path.join(HERE, "checkpoints", "swin-t-20260814-083536_best.pt"),
                      map_location="cpu", weights_only=False)
    run_id = ckpt.get("run_id", "swin-t-20260814-083536")
    fp32 = os.path.join(HERE, "export", run_id, "model_fp32.onnx")
    print(f"onnx: {fp32}")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    mname = cfg["model"]["name"]
    if mname.startswith("timm/"):
        mname = mname[5:]
    model = timm.create_model(mname, pretrained=False, num_classes=1).to(device).eval()
    model.load_state_dict(ckpt["state_dict"])
    threshold = float(cfg["threshold"])

    sess = ort.InferenceSession(fp32, providers=["CPUExecutionProvider"])
    inp_name = sess.get_inputs()[0].name

    root = cfg["data"]["root"]
    n_total = int(os.environ.get("DRIFT_N", "200"))
    half = n_total // 2
    # Build full dataset, then pick a stratified index (first `half` fake + first
    # `half` real by manifest order, deterministic) so both classes are present.
    full = ds.ForensicsDataset(os.path.join(root, cfg["data"]["webproxy_csv"]), root,
                               webproxy=True, webproxy_seed=cfg["data"].get("webproxy_seed", 323))
    fake_idx = [i for i, l in enumerate(full.labels) if l == 1][:half]
    real_idx = [i for i, l in enumerate(full.labels) if l == 0][:half]
    idx = fake_idx + real_idx
    print(f"web-proxy stratified sample: {len(idx)} (fake={len(fake_idx)} real={len(real_idx)})")

    torch_probs, onnx_probs, labels = [], [], []
    worst = (0.0, -1)
    for k, i in enumerate(idx):
        x, y, _ = full[i]
        with torch.no_grad():
            logit = model(x.unsqueeze(0).to(device)).squeeze(1)
            tp = torch.sigmoid(logit.float()).item()
        op = sess.run(None, {inp_name: x.numpy()[None]})[0]
        if op.ndim == 2:
            op = op.reshape(-1)
        ov = float(op[0])
        if ov > 1.0 or ov < 0.0:  # raw logit -> sigmoid
            ov = 1.0 / (1.0 + np.exp(-ov))
        d = abs(tp - ov)
        if d > worst[0]:
            worst = (d, i)
        torch_probs.append(tp)
        onnx_probs.append(ov)
        labels.append(y)
        if (k + 1) % 50 == 0:
            print(f"  checked {k + 1}/{len(idx)}")

    torch_probs = np.array(torch_probs)
    onnx_probs = np.array(onnx_probs)
    labels = np.array(labels)
    maxdiff = float(np.max(np.abs(torch_probs - onnx_probs)))
    wi = worst[1]
    print(f"  [diag] worst abs diff {worst[0]:.3e} at idx {wi} "
          f"(label={full.labels[wi]} torch={torch_probs[wi]:.4f} onnx={onnx_probs[wi]:.4f})")

    t_bacc, t_rf, t_rr = balanced_acc(torch_probs, labels, threshold)
    o_bacc, o_rf, o_rr = balanced_acc(onnx_probs, labels, threshold)
    ad = np.abs(torch_probs - onnx_probs)
    decision_flips = int(((torch_probs >= threshold) != (onnx_probs >= threshold)).sum())

    report = {
        "run_id": run_id,
        "onnx": fp32,
        "n_samples": int(len(labels)),
        "n_fake": int((labels == 1).sum()),
        "n_real": int((labels == 0).sum()),
        "threshold": threshold,
        "max_abs_prob_diff": maxdiff,
        "median_abs_prob_diff": float(np.median(ad)),
        "mean_abs_prob_diff": float(ad.mean()),
        "n_diff_gt_0.01": int((ad > 0.01).sum()),
        "n_diff_gt_0.05": int((ad > 0.05).sum()),
        "decision_flips_at_threshold": decision_flips,
        "torch": {"bacc_thr": round(float(t_bacc), 5), "rec_fake": round(float(t_rf), 5),
                  "rec_real": round(float(t_rr), 5)},
        "onnx": {"bacc_thr": round(float(o_bacc), 5), "rec_fake": round(float(o_rf), 5),
                 "rec_real": round(float(o_rr), 5)},
    }
    rep_path = os.path.join(HERE, "drift_swin_report.json")
    with open(rep_path, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2, sort_keys=True)
    print(json.dumps(report, indent=2, sort_keys=True))
    print(f"\nmax abs prob diff = {maxdiff:.3e}  |  torch bacc={t_bacc:.4f} (rf={t_rf:.3f},rr={t_rr:.3f})"
          f"  onnx bacc={o_bacc:.4f} (rf={o_rf:.3f},rr={o_rr:.3f})")


if __name__ == "__main__":
    main()
