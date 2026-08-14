"""Bisect the convnext/swin AMP collapse. 120 real-data steps per condition,
watch loss + logit spread (collapse signature: loss->0.693, logit std->0)."""
import os
import sys

sys.path.insert(0, r"G:/poidh-ai-image-detector/ml")
os.chdir(r"G:/poidh-ai-image-detector/ml")

import numpy as np
import torch
import torch.nn as nn
import timm

import dataset as ds
from train import make_loader

torch.manual_seed(323)
np.random.seed(323)
device = torch.device("cuda")

TRANSFORM = ds.build_train_transform({"img_size": 224, "jpeg_aug": {
    "enabled": True, "q_min": 60, "q_max": 100, "prob": 1.0,
    "random_resized_crop": {"scale": [0.4, 1.0], "ratio": [0.75, 1.333]}}})


def run_cond(label, name, pretrained, lr, amp, steps=120):
    print(f"=== {label} ===", flush=True)
    model = timm.create_model(name, pretrained=pretrained, num_classes=1, drop_rate=0.0).to(device)
    loader, _ = make_loader("splits/train.csv", "H:/poidh323-data", TRANSFORM,
                            64, shuffle=True, balanced=True, num_workers=2, max_samples=0)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    lossf = nn.BCEWithLogitsLoss()
    scaler = torch.cuda.amp.GradScaler(enabled=amp)
    for step, (x, y, _) in enumerate(loader):
        if step >= steps:
            break
        x, y = x.to(device), y.to(device).float()
        if amp:
            with torch.autocast("cuda", dtype=torch.float16):
                logit = model(x).squeeze(1)
                loss = lossf(logit, y)
        else:
            logit = model(x).squeeze(1)
            loss = lossf(logit, y)
        opt.zero_grad()
        scaler.scale(loss).backward()
        scaler.step(opt)
        scaler.update()
        if step % 20 == 0 or step == steps - 1:
            with torch.no_grad():
                lo = logit.detach().float()
            print(f"  s{step:3d} loss={loss.item():.4f} logit_std={lo.std():.4f} scale={scaler.get_scale():.0f}",
                  flush=True)


def main():
    run_cond("convnext AMP-off fp32", "convnext_tiny", True, 1e-3, False)
    run_cond("convnext AMP lr1e-4", "convnext_tiny", True, 1e-4, True)
    run_cond("convnext AMP random-init", "convnext_tiny", False, 1e-3, True)


if __name__ == "__main__":
    main()
