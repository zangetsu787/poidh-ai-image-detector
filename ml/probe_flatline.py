"""Probe: why do convnext_tiny / swin_tiny flatline at loss ln2 while efficientnet_b1 learns?
Runs 10 real-data steps per model, prints loss, logits stats, grad norms."""
import os
import sys

sys.path.insert(0, r"G:/poidh-ai-image-detector/ml")
os.chdir(r"G:/poidh-ai-image-detector/ml")

import numpy as np
import torch
import torch.nn as nn
import timm

import dataset as ds

torch.manual_seed(323)
np.random.seed(323)
device = torch.device("cuda")

def probe(name, steps=10):
    model = timm.create_model(name, pretrained=True, num_classes=1, drop_rate=0.0).to(device)
    loader, _ = __import__("train").make_loader(
        "splits/train.csv", "H:/poidh323-data",
        ds.build_train_transform({"img_size": 224, "jpeg_aug": {"enabled": True, "q_min": 60, "q_max": 100, "prob": 1.0, "random_resized_crop": {"scale": [0.4, 1.0], "ratio": [0.75, 1.333]}}}),
        32, shuffle=True, balanced=True, num_workers=2, max_samples=0)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
    lossf = nn.BCEWithLogitsLoss()
    scaler = torch.cuda.amp.GradScaler()
    print(f"=== {name} ===")
    for step, (x, y, _) in enumerate(loader):
        if step >= steps:
            break
        x, y = x.to(device), y.to(device).float()
        with torch.autocast("cuda", dtype=torch.float16):
            logit = model(x).squeeze(1)
            loss = lossf(logit, y)
        opt.zero_grad()
        scaler.scale(loss).backward()
        gn = max(p.grad.abs().max().item() for p in model.parameters() if p.grad is not None)
        scaler.step(opt)
        scaler.update()
        with torch.no_grad():
            lo = logit.detach().float()
        print(f"  step {step}: loss={loss.item():.4f} logit[min={lo.min():+.3f} max={lo.max():+.3f} std={lo.std():.3f}] gradmax={gn:.4f}")

def main():
    probe("efficientnet_b1")
    probe("convnext_tiny")
    probe("swin_tiny_patch4_window7_224")


if __name__ == "__main__":
    main()
