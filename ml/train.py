# -*- coding: utf-8 -*-
"""POIDH #323 — training entrypoint.

Usage:
  env -u PYTHONPATH python3 G:\\poidh-ai-image-detector\\ml\\train.py --config configs/b1-baseline.yaml
  env -u PYTHONPATH python3 G:\\poidh-ai-image-detector\\ml\\train.py --config configs/b1-baseline.yaml --dry-run
  env -u PYTHONPATH python3 G:\\poidh-ai-image-detector\\ml\\train.py --config configs/b1-baseline.yaml --max-images 2000 --epochs 2

Writes ml/runs/runs.csv rows: config, run_id, epoch, val balanced-acc @ 0.65 under BOTH
conventions (below-threshold-counted-as-real, and selective-exclusion), web-proxy acc.
Checkpoints are saved to ml/checkpoints/.
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import os
import sys
import time
from datetime import datetime, timezone

import numpy as np
import torch
import torch.nn as nn
import yaml
from torch.utils.data import DataLoader, WeightedRandomSampler
from torch.utils.tensorboard import SummaryWriter

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import dataset as ds  # noqa: E402

RUNS_CSV = os.path.join(HERE, "runs", "runs.csv")
CKPT_DIR = os.path.join(HERE, "checkpoints")


# ----------------------------------------------------------------------------
def parse_args():
    ap = argparse.ArgumentParser(description="POIDH #323 trainer", formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    ap.add_argument("--config", required=True, help="path to YAML config")
    ap.add_argument("--dry-run", action="store_true",
                    help="validate config, build model, run 2 optimizer steps on synthetic data, then exit")
    ap.add_argument("--smoke", action="store_true",
                    help="same as --dry-run (explicit alias for CI smoke tests)")
    ap.add_argument("--epochs", type=int, default=0, help="override config epochs")
    ap.add_argument("--max-images", type=int, default=0, help="cap images per split (smoke)")
    ap.add_argument("--batch-size", type=int, default=0, help="override config batch_size")
    ap.add_argument("--seed", type=int, default=0, help="override config seed")
    ap.add_argument("--device", default="auto", help="auto | cuda | cpu")
    ap.add_argument("--out", default=RUNS_CSV, help="runs.csv path")
    ap.add_argument("--tag", default="", help="optional run tag appended to run_id")
    ap.add_argument("--no-tb", action="store_true", help="disable TensorBoard SummaryWriter logging")
    return ap.parse_args()


def load_config(path: str) -> dict:
    with open(path, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    required = ["model", "train", "data", "threshold"]
    for k in required:
        if k not in cfg:
            raise SystemExit(f"config {path} missing required key '{k}'")
    cfg.setdefault("seed", 323)
    cfg.setdefault("eval_every", 1)
    return cfg


def build_model(cfg: dict) -> nn.Module:
    import timm
    m = cfg["model"]
    name = m["name"]
    if name.startswith("timm/"):
        name = name[len("timm/"):]
    model = timm.create_model(name, pretrained=m.get("pretrained", True),
                              num_classes=1, drop_rate=m.get("drop_rate", 0.0))
    init_from = m.get("init_from")
    if init_from:
        _load_init_backbone(model, init_from, bool(m.get("init_head", False)))
    return model


def _load_init_backbone(model: nn.Module, init_from: str, load_head: bool):
    """Load a pretrained backbone (e.g. Community Forensics commfor-384) into a
    freshly-built timm model. Strips common module prefixes (vit./model.), loads
    every backbone key whose shape matches, and (optionally) the head. Logs what
    was matched / skipped / missing so the run is auditable."""
    import os as _os
    import safetensors.torch as _st
    here = _os.path.dirname(_os.path.abspath(__file__))
    if not _os.path.isabs(init_from):
        init_from = _os.path.join(here, init_from)
    if init_from.endswith(".safetensors"):
        sd = _st.load_file(init_from)
    else:
        sd = torch.load(init_from, map_location="cpu", weights_only=False)
        sd = sd.get("state_dict", sd) if isinstance(sd, dict) else sd
    flat = {}
    for k, v in sd.items():
        nk = k
        if nk.startswith("vit."):
            nk = nk[len("vit."):]
        if nk.startswith("model."):
            nk = nk[len("model."):]
        flat[nk] = v
    model_sd = model.state_dict()
    head_keys = {"head.weight", "head.bias"}
    to_load, matched, skipped = {}, [], []
    for k, v in flat.items():
        if k in head_keys:
            if load_head and k in model_sd and tuple(model_sd[k].shape) == tuple(v.shape):
                to_load[k] = v
                matched.append(k)
            else:
                skipped.append(k)
            continue
        if k in model_sd and tuple(model_sd[k].shape) == tuple(v.shape):
            to_load[k] = v
            matched.append(k)
        else:
            skipped.append(k)
    missing, unexpected = model.load_state_dict(to_load, strict=False)
    print(f"[init_from] {init_from}")
    print(f"  backbone keys loaded: {len(matched)} (init_head={load_head})")
    print(f"  missing (kept fresh init): {list(missing)[:12]}{'...' if len(missing) > 12 else ''}")
    print(f"  skipped/mismatched: {skipped[:12]}{'...' if len(skipped) > 12 else ''}")


def make_loader(manifest, root, transform, batch_size, shuffle, balanced=False,
                num_workers=4, max_samples=0, webproxy=False, webproxy_seed=323,
                img_size=224):
    d = ds.ForensicsDataset(os.path.join(root, manifest), root, transform=transform,
                            webproxy=webproxy, webproxy_seed=webproxy_seed,
                            max_samples=max_samples, img_size=img_size)
    if balanced and shuffle:
        counts = np.bincount(d.labels)
        w = np.array([1.0 / counts[l] for l in d.labels])
        sampler = WeightedRandomSampler(torch.from_numpy(w.astype(np.float64)),
                                        num_samples=len(d), replacement=True)
        loader = DataLoader(d, batch_size=batch_size, sampler=sampler,
                            num_workers=num_workers, pin_memory=True, drop_last=True)
    else:
        loader = DataLoader(d, batch_size=batch_size, shuffle=shuffle,
                            num_workers=num_workers, pin_memory=True, drop_last=False)
    return loader, d


@torch.no_grad()
def evaluate(model, loader, device, threshold, amp_enabled):
    model.eval()
    probs, labels = [], []
    for x, y, _ in loader:
        x, y = x.to(device), y.to(device)
        with torch.autocast("cuda", dtype=torch.float16, enabled=amp_enabled and device.type == "cuda"):
            logit = model(x).squeeze(1)
        p = torch.sigmoid(logit.float())
        probs.append(p.cpu().numpy())
        labels.append(y.cpu().numpy())
    probs = np.concatenate(probs) if probs else np.array([], dtype=np.float64)
    labels = np.concatenate(labels) if labels else np.array([], dtype=np.int64)
    if len(labels) == 0:
        model.train()
        return {"bacc_thr": 0.0, "bacc_sel": 0.0, "sel_coverage": 0.0, "acc_thr": 0.0,
                "auc": 0.0, "rec_fake_thr": 0.0, "rec_real_thr": 0.0}

    def bacc(pred, lab):
        tp = ((pred == 1) & (lab == 1)).sum()
        tn = ((pred == 0) & (lab == 0)).sum()
        fn = ((pred == 0) & (lab == 1)).sum()
        fp = ((pred == 1) & (lab == 0)).sum()
        rec_fake = tp / max(1, tp + fn)
        rec_real = tn / max(1, tn + fp)
        return 0.5 * (rec_fake + rec_real), rec_fake, rec_real

    # convention A: below-threshold counted as real
    pred_a = (probs >= threshold).astype(int)
    bacc_a, rf_a, rr_a = bacc(pred_a, labels)
    acc_a = float((pred_a == labels).mean())
    # convention B: selective exclusion — abstain only near the decision
    # boundary (confident in EITHER direction), score the rest.
    mask = (probs >= threshold) | (probs <= 1.0 - threshold)
    coverage = float(mask.mean())
    if mask.sum() > 0:
        bacc_b, rf_b, rr_b = bacc(pred_a[mask], labels[mask])
    else:
        bacc_b, rf_b, rr_b = 0.0, 0.0, 0.0
    # AUC (bonus) — rank-based, O(n log n)
    order = np.argsort(probs, kind="mergesort")
    ranks = np.empty_like(order, dtype=np.float64)
    ranks[order] = np.arange(1, len(probs) + 1)
    pos = labels == 1
    n_pos, n_neg = int(pos.sum()), int((~pos).sum())
    auc = 0.0
    if n_pos and n_neg:
        auc = (ranks[pos].sum() - n_pos * (n_pos + 1) / 2.0) / (n_pos * n_neg)
    model.train()
    return {"bacc_thr": float(bacc_a), "bacc_sel": float(bacc_b), "sel_coverage": coverage,
            "acc_thr": acc_a, "auc": auc, "rec_fake_thr": float(rf_a), "rec_real_thr": float(rr_a)}


def append_run_row(out_csv, row: dict):
    os.makedirs(os.path.dirname(out_csv), exist_ok=True)
    cols = ["run_id", "config", "epoch", "train_loss", "val_loss", "val_bacc_thr",
            "val_bacc_sel", "val_sel_coverage", "val_acc_thr", "val_auc",
            "webproxy_bacc_thr", "webproxy_bacc_sel", "webproxy_sel_coverage",
            "threshold", "lr", "checkpoint", "elapsed_min"]
    new = not os.path.exists(out_csv)
    with open(out_csv, "a", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=cols, extrasaction="ignore")
        if new:
            w.writeheader()
        w.writerow(row)


def save_ckpt(model, cfg, run_id, epoch, metrics, path):
    torch.save({"run_id": run_id, "config": cfg, "epoch": epoch,
                "metrics": metrics, "state_dict": model.state_dict()}, path)


def main():
    args = parse_args()
    cfg = load_config(args.config)
    if args.epochs:
        cfg["train"]["epochs"] = args.epochs
    if args.batch_size:
        cfg["train"]["batch_size"] = args.batch_size
    if args.seed:
        cfg["seed"] = args.seed

    torch.manual_seed(cfg["seed"])
    np.random.seed(cfg["seed"])
    device = torch.device("cuda" if torch.cuda.is_available() and args.device != "cpu" else "cpu")
    if args.device == "cpu":
        device = torch.device("cpu")
    amp = bool(cfg["train"].get("amp", True)) and device.type == "cuda"
    print(f"device={device}  amp={amp}  torch={torch.__version__}  cuda={torch.cuda.is_available()}")

    cfg_name = os.path.splitext(os.path.basename(args.config))[0]
    run_id = f"{cfg_name}-{datetime.now(timezone.utc).strftime('%Y%m%d-%H%M%S')}"
    if args.tag:
        run_id += f"-{args.tag}"

    # TensorBoard telemetry (per-step + per-epoch). Disabled with --no-tb.
    tb_dir = os.path.abspath(os.path.join(CKPT_DIR, "..", "runs", "tb", run_id))
    writer = SummaryWriter(log_dir=tb_dir) if not args.no_tb else None

    model = build_model(cfg).to(device)
    print(f"model={cfg['model']['name']} params={sum(p.numel() for p in model.parameters())/1e6:.1f}M")

    if args.dry_run or args.smoke:
        # --- smoke path: synthetic data, 2 steps, no real manifest required ----
        print("DRY-RUN/SMOKE: synthetic 2-image training sanity check (no real data needed)")
        opt = torch.optim.AdamW(model.parameters(), lr=1e-3)
        lossf = nn.BCEWithLogitsLoss()
        for step in range(2):
            x = torch.randn(2, 3, cfg["model"]["img_size"], cfg["model"]["img_size"], device=device)
            y = torch.tensor([1.0, 0.0], device=device)
            with torch.autocast("cuda", dtype=torch.float16, enabled=amp):
                logit = model(x).squeeze(1)
                loss = lossf(logit, y)
            if amp:
                opt.zero_grad(); scaler = torch.cuda.amp.GradScaler()
                scaler.scale(loss).backward(); scaler.step(opt); scaler.update()
            else:
                opt.zero_grad(); loss.backward(); opt.step()
            print(f"  step {step} loss={loss.item():.4f}")
        print("SMOKE OK — no GPU hang, forward/backward/step all clean")
        if writer is not None:
            writer.close()
        return 0

    root = cfg["data"]["root"]
    tr = cfg["train"]
    max_images = args.max_images or 0
    train_loader, _ = make_loader(cfg["data"]["train_csv"], root,
                                  ds.build_train_transform(cfg["model"] | cfg["train"]),
                                  tr["batch_size"], shuffle=True,
                                  balanced=tr.get("balanced_sampler", True),
                                  num_workers=tr.get("workers", 4), max_samples=max_images)
    val_loader, _ = make_loader(cfg["data"]["crossgen_csv"], root,
                                ds.build_eval_transform(cfg["model"].get("img_size", 224)),
                                tr["batch_size"], shuffle=False,
                                num_workers=tr.get("workers", 4), max_samples=max_images,
                                img_size=cfg["model"].get("img_size", 224))
    web_loader, _ = make_loader(cfg["data"]["webproxy_csv"], root, None,
                                tr["batch_size"], shuffle=False,
                                num_workers=tr.get("workers", 4), max_samples=max_images,
                                webproxy=True, webproxy_seed=cfg["data"].get("webproxy_seed", 323),
                                img_size=cfg["model"].get("img_size", 224))
    print(f"train={len(train_loader.dataset)} crossgen_val={len(val_loader.dataset)} "
          f"webproxy_val={len(web_loader.dataset)}")

    lr = float(tr.get("lr", 1e-3))
    wd = float(tr.get("weight_decay", 1e-4))
    lossf = nn.BCEWithLogitsLoss()
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=wd)
    steps_per_ep = max(1, len(train_loader))
    warm = int(tr.get("warmup_epochs", 1)) * steps_per_ep
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, tr["epochs"] * steps_per_ep - warm))
    scaler = torch.cuda.amp.GradScaler(enabled=amp)

    threshold = float(cfg["threshold"])
    t_start = time.time()
    best = -1.0
    best_path = None
    for ep in range(1, tr["epochs"] + 1):
        model.train()
        running, nb = 0.0, 0
        for bi, (x, y, _) in enumerate(train_loader):
            x, y = x.to(device), y.to(device).float()
            with torch.autocast("cuda", dtype=torch.float16, enabled=amp):
                logit = model(x).squeeze(1)
                loss = lossf(logit, y)
            global_step = (ep - 1) * steps_per_ep + bi
            if amp:
                opt.zero_grad()
                scaler.scale(loss).backward()
                grad_norm = math.sqrt(sum((p.grad.norm() ** 2).item() for p in model.parameters() if p.grad is not None))
                scaler.step(opt)
                scaler.update()
            else:
                opt.zero_grad()
                loss.backward()
                grad_norm = math.sqrt(sum((p.grad.norm() ** 2).item() for p in model.parameters() if p.grad is not None))
                opt.step()
            if writer is not None:
                writer.add_scalar('train/loss', loss.item(), global_step)
                if bi % 50 == 0:
                    writer.add_scalar('train/lr', opt.param_groups[0]['lr'], global_step)
                    writer.add_scalar('train/grad_norm', grad_norm, global_step)
                    writer.add_scalar('sys/gpu_mem_mb', torch.cuda.max_memory_allocated() / 1e6, global_step)
            if warm > 0 and (ep - 1) * steps_per_ep + bi < warm:
                pass  # constant lr during warmup
            else:
                sched.step()
            running += loss.item() * len(x)
            nb += len(x)
            if bi % 50 == 0:
                print(f"  ep {ep}/{tr['epochs']} batch {bi}/{len(train_loader)} loss={loss.item():.4f}")
        train_loss = running / max(1, nb)

        if ep % cfg.get("eval_every", 1) == 0:
            m_val = evaluate(model, val_loader, device, threshold, amp)
            m_web = evaluate(model, web_loader, device, threshold, amp)
            ckpt = os.path.join(CKPT_DIR, f"{run_id}_ep{ep:02d}_bacc{m_val['bacc_thr']:.4f}.pt")
            save_ckpt(model, cfg, run_id, ep, {**m_val, **{"webproxy": m_web}}, ckpt)
            if m_val["bacc_thr"] > best:
                best = m_val["bacc_thr"]
                best_path = ckpt
            row = {"run_id": run_id, "config": cfg_name, "epoch": ep,
                   "train_loss": round(train_loss, 5),
                   "val_loss": "", "val_bacc_thr": round(m_val["bacc_thr"], 5),
                   "val_bacc_sel": round(m_val["bacc_sel"], 5),
                   "val_sel_coverage": round(m_val["sel_coverage"], 5),
                   "val_acc_thr": round(m_val["acc_thr"], 5),
                   "val_auc": round(m_val["auc"], 5),
                   "webproxy_bacc_thr": round(m_web["bacc_thr"], 5),
                   "webproxy_bacc_sel": round(m_web["bacc_sel"], 5),
                   "webproxy_sel_coverage": round(m_web["sel_coverage"], 5),
                   "threshold": threshold, "lr": lr, "checkpoint": os.path.basename(ckpt),
                   "elapsed_min": round((time.time() - t_start) / 60, 2)}
            append_run_row(args.out, row)
            print(f"  ep {ep} val_bacc_thr={m_val['bacc_thr']:.4f} val_bacc_sel={m_val['bacc_sel']:.4f} "
                  f"webproxy_bacc_thr={m_web['bacc_thr']:.4f} webproxy_bacc_sel={m_web['bacc_sel']:.4f}")
            if writer is not None:
                gse = ep * steps_per_ep
                writer.add_scalar('val/bacc_thr', m_val['bacc_thr'], gse)
                writer.add_scalar('val/bacc_sel', m_val['bacc_sel'], gse)
                writer.add_scalar('val/coverage', m_val['sel_coverage'], gse)
                writer.add_scalar('val/auc', m_val['auc'], gse)
                writer.add_scalar('webproxy/bacc_thr', m_web['bacc_thr'], gse)
                writer.add_scalar('webproxy/bacc_sel', m_web['bacc_sel'], gse)
                writer.add_scalar('webproxy/coverage', m_web['sel_coverage'], gse)
                writer.flush()
        else:
            ckpt = os.path.join(CKPT_DIR, f"{run_id}_ep{ep:02d}.pt")
            save_ckpt(model, cfg, run_id, ep, {"train_loss": train_loss}, ckpt)

    if best_path:
        best_final = os.path.join(CKPT_DIR, f"{run_id}_best.pt")
        import shutil
        shutil.copy(best_path, best_final)
        print(f"best ckpt: {best_final} (val_bacc_thr={best:.4f})")
    print("training complete")
    if writer is not None:
        writer.flush()
        writer.close()
    return 0


if __name__ == "__main__":
    sys.exit(main())
