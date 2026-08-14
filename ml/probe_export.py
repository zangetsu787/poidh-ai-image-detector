"""Isolate the in-browser accuracy collapse: torch vs fp32-onnx vs int8-onnx
on the same webproxy images with the SAME eval transform."""
import csv
import os
import sys

sys.path.insert(0, r"G:/poidh-ai-image-detector/ml")
os.chdir(r"G:/poidh-ai-image-detector/ml")

import numpy as np
import torch
import onnxruntime as ort
from PIL import Image

import dataset as ds

torch.manual_seed(323)
np.random.seed(323)

CKPT = r"G:/poidh-ai-image-detector/ml/checkpoints/b1-baseline-20260813-203017_best.pt"
FP32 = r"G:/poidh-ai-image-detector/ml/export/b1-baseline-20260813-203017/model_fp32.onnx"
FP16 = r"G:/poidh-ai-image-detector/ml/export/b1-baseline-20260813-203017/model_fp16.onnx"
INT8 = r"G:/poidh-ai-image-detector/ml/export/b1-baseline-20260813-203017/model_int8.onnx"

tf = ds.build_eval_transform(224)

# sample 200 images (100 fake / 100 real) from webproxy_val manifest
rows = list(csv.DictReader(open(r"H:/poidh323-data/splits/webproxy_val.csv", encoding="utf-8")))
fakes = [r for r in rows if r["label"] == "1"][:100]
reals = [r for r in rows if r["label"] == "0"][:100]
sample = fakes + reals

def imgs():
    xs, ys = [], []
    for r in sample:
        p = os.path.join(r"H:/poidh323-data/raw_images", r["path"])
        try:
            im = Image.open(p).convert("RGB")
            xs.append(tf(im).unsqueeze(0))
            ys.append(int(r["label"]))
        except Exception:
            pass
    return torch.cat(xs), torch.tensor(ys)

x, y = imgs()
print("n =", len(y), "| fakes:", int((y == 1).sum()), "reals:", int((y == 0).sum()))

# torch
ck = torch.load(CKPT, map_location="cpu", weights_only=False)
import timm
m = timm.create_model("efficientnet_b1", pretrained=False, num_classes=1, drop_rate=0.0)
m.load_state_dict(ck["state_dict"])
m.eval()
with torch.no_grad():
    pt = torch.sigmoid(m(x).squeeze(1)).numpy()

# onnx sessions (models are exported with FIXED batch 1 — run per image)
def run_onnx(path):
    sess = ort.InferenceSession(path, providers=["CPUExecutionProvider"])
    iname = sess.get_inputs()[0].name
    want_f16 = "float16" in sess.get_inputs()[0].type
    ps = []
    for i in range(len(x)):
        xi = x[i:i + 1].numpy().astype(np.float16) if want_f16 else x[i:i + 1].numpy()
        out = sess.run(None, {iname: xi})[0]
        flat = out.reshape(1, -1)
        if flat.shape[1] >= 2:
            z = np.exp(flat - flat.max(1, keepdims=True))
            p = z[0, 1] / z[0].sum()
        else:
            p = 1 / (1 + np.exp(-flat[0, 0]))
        ps.append(p)
    return np.array(ps)

p32 = run_onnx(FP32)
p16 = run_onnx(FP16)
p8 = run_onnx(INT8)

def bacc(p, t=0.65):
    pred = (p >= t).astype(int)
    tp = ((pred == 1) & (y.numpy() == 1)).sum()
    tn = ((pred == 0) & (y.numpy() == 0)).sum()
    fn = ((pred == 0) & (y.numpy() == 1)).sum()
    fp = ((pred == 1) & (y.numpy() == 0)).sum()
    return 0.5 * (tp / max(1, tp + fn) + tn / max(1, tn + fp)), pred.mean()

for name, p in [("torch", pt), ("onnx_fp32", p32), ("onnx_fp16", p16), ("onnx_int8", p8)]:
    ba, pc = bacc(p)
    print(f"{name:11s} bacc@0.65={ba:.4f}  pct_ai={pc:.3f}  mean_p={p.mean():.3f}  std_p={p.std():.3f}")
print("torch vs fp32 max|diff|:", np.abs(pt - p32).max(), "| fp32 vs int8:", np.abs(p32 - p8).max())
