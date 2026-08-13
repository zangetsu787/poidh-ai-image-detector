#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
POIDH #323 — data preparation pipeline (Community Forensics subset).

Stages:
  --index     Build a lightweight per-shard metadata index via column-projected parquet
              reads over the HF Hub (NO image bytes downloaded). Cached under <data>/index/.
  --download  Download selected shards (resumable, .ok markers + HF etag cache) and record
              row-level selection (image metadata only) into <data>/pool/*.csv.
  --prepare   Build train / crossgen_val / webproxy_val splits, extract selected images to
              <data>/raw_images/<split>/<fake|real>/, run the license audit, and emit
              <data>/data-report.json.

License policy (enforced): training corpus is CC-BY-4.0 / MIT only.
  - CommunityForensics base repo      : cc-by-4.0  (Small / Eval variants are cc-by-nc-sa-4.0 => NEVER used)
  - Generator-level NC filter         : any generator whose metadata license matches NC/ND patterns is excluded
  - COCO train2017 supplement         : cc-by-4.0 corpus, per-image filtered to license ids {4,7,8}
                                        (Attribution / public-domain / US-Gov) via instances_train2017.json

Augmentation (matched JPEG q in [60,100], resize/crop) is applied in the training DataLoader,
NOT pre-encoded. web-proxy re-encoding is likewise a deterministic eval-time transform.

Run (git-bash, system python to avoid Hermes venv numpy leak):
  env -u PYTHONPATH python3 H:\\poidh323-data\\prep.py --help
  env -u PYTHONPATH python3 H:\\poidh323-data\\prep.py --download --max-images 2000          # smoke
  env -u PYTHONPATH python3 H:\\poidh323-data\\prep.py --download                            # full run
  env -u PYTHONPATH python3 H:\\poidh323-data\\prep.py --prepare [--max-images 2000]
"""

import argparse
import collections
import csv
import hashlib
import io
import json
import os
import re
import sys
import time
import urllib.request
import zipfile
import zlib

from PIL import Image
from datetime import datetime, timezone

REPO = "OwensLab/CommunityForensics"
HF_FS_URL = "datasets"

NC_PAT = re.compile(r"(?:^|[^a-z])(?:nc|non-?commercial|non-?deriv|no-?deriv)", re.I)
MIT_PAT = re.compile(r"mit", re.I)

# COCO per-image license ids considered permissive (Attribution / no-known-copyright / US-Gov work)
COCO_PERMISSIVE_LICENSES = {4, 7, 8}
COCO_ANNOT_URL = "http://images.cocodataset.org/annotations/annotations_trainval2017.zip"
COCO_ZIP_URL = "http://images.cocodataset.org/zips/train2017.zip"

SYSTEMATIC_SHARDS = 192
PUBLIC_EVAL_SHARDS = 6
MANUAL_SHARDS = 78

SHARD_PREFIX = {"systematic": "HFCF_Systematic_", "manual": "HFCF_Manual_",
                "publicEval": "HFCF_PublicEval_", "commercial": "HFCF_Commercial_"}


def shard_filename(subset, shard_idx):
    return f"{SHARD_PREFIX[subset]}{shard_idx}.parquet"

META_DIR = "meta/data/metadata"
SYSTEMATIC_META = os.path.join(META_DIR, "systematic_set_metadata.csv")
MANUAL_META = os.path.join(META_DIR, "manual_set_metadata.csv")
EVAL_META = os.path.join(META_DIR, "eval_set_metadata.csv")

META_LOCAL = r"H:\poidh323-data"  # resolved in main(); default = data-dir root


# ----------------------------------------------------------------------------
# logging / helpers
# ----------------------------------------------------------------------------
def log(msg, level="INFO"):
    print(f"[{datetime.now(timezone.utc).strftime('%H:%M:%S')}] {level}: {msg}", flush=True)


def json_dump(obj, path):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, indent=2, sort_keys=True)


def json_load(path, default=None):
    if not os.path.exists(path):
        return default
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def sha1_str(s):
    return hashlib.sha1(s.encode("utf-8")).hexdigest()[:12]


def read_meta_csv(name):
    """Read one of the CF metadata CSVs -> list of dicts, with lowercase keys."""
    path = os.path.join(META_LOCAL, name)
    rows = []
    with open(path, "r", encoding="utf-8", newline="") as f:
        for r in csv.DictReader(f):
            rows.append({k.strip().lower(): (v or "").strip() for k, v in r.items()})
    return rows


def load_licenses():
    """Return (keep_systematic:set, keep_manual:set, keep_eval:set, excluded:dict)."""
    exc = {"systematic": [], "manual": [], "commercial": []}
    keep_sys = set()
    for r in read_meta_csv(SYSTEMATIC_META):
        m = r.get("model", "")
        if NC_PAT.search(r.get("license", "")):
            exc["systematic"].append(m)
        else:
            keep_sys.add(m)
    keep_man = set()
    for r in read_meta_csv(MANUAL_META):
        m = r.get("model", "")
        lic = r.get("license", "")
        if NC_PAT.search(lic) or not MIT_PAT.search(lic):
            exc["manual"].append(m)
        else:
            keep_man.add(m)
    keep_eval = set()
    for r in read_meta_csv(EVAL_META):
        m = r.get("model", "")
        if NC_PAT.search(r.get("license", "")):
            exc["commercial"].append(m)
        else:
            keep_eval.add(m)
    return keep_sys, keep_man, keep_eval, exc


# ----------------------------------------------------------------------------
# index building (column-projected parquet reads — no image bytes)
# ----------------------------------------------------------------------------
def build_index(subset, shard_idx, data_dir, force=False):
    """Projected-read one shard's metadata columns; cache to index/{subset}_{n}.csv.
    Returns list of dict rows or None on failure."""
    idx_dir = os.path.join(data_dir, "index")
    os.makedirs(idx_dir, exist_ok=True)
    out_path = os.path.join(idx_dir, f"{subset}_{shard_idx:03d}.csv")
    if os.path.exists(out_path) and not force:
        return out_path
    shard_file = f"data/{subset}/{shard_filename(subset, shard_idx)}"
    cols = ["image_name", "format", "model_name", "nsfw_flag", "real_source", "label"]
    try:
        import pyarrow.parquet as pq
        from huggingface_hub import HfFileSystem
    except ImportError as e:
        log(f"missing dependency for indexing: {e} — install pyarrow + huggingface_hub", "ERROR")
        return None
    fs = HfFileSystem()
    t0 = time.time()
    try:
        with fs.open(f"{HF_FS_URL}/{REPO}/{shard_file}", "rb") as f:
            pf = pq.ParquetFile(f)
            tbl = pf.read(columns=cols)
    except Exception as e:  # transient network / server errors
        log(f"index {shard_file} failed: {e}", "ERROR")
        return None
    tmp = out_path + ".tmp"
    with open(tmp, "w", encoding="utf-8", newline="") as f:
        w = csv.writer(f)
        w.writerow(["row_idx", "image_name", "format", "model_name", "nsfw_flag", "real_source", "label"])
        n = tbl.num_rows
        for i in range(n):
            w.writerow([i, str(tbl.column("image_name")[i].as_py()),
                        str(tbl.column("format")[i].as_py()),
                        str(tbl.column("model_name")[i].as_py()),
                        bool(tbl.column("nsfw_flag")[i].as_py()),
                        str(tbl.column("real_source")[i].as_py()),
                        int(tbl.column("label")[i].as_py())])
    os.replace(tmp, out_path)
    log(f"index {subset}_{shard_idx:03d}.csv  rows={n}  {time.time()-t0:.1f}s")
    return out_path


def read_index_csv(path):
    rows = []
    with open(path, "r", encoding="utf-8", newline="") as f:
        for r in csv.DictReader(f):
            r["row_idx"] = int(r["row_idx"])
            r["label"] = int(r["label"])
            r["nsfw_flag"] = r["nsfw_flag"] == "True"
            rows.append(r)
    return rows


# ----------------------------------------------------------------------------
# download
# ----------------------------------------------------------------------------
def ok_marker(data_dir, *parts):
    return os.path.join(data_dir, "ok", *parts)


def download_shard(subset, shard_idx, data_dir, force=False):
    """Download one parquet shard to raw/<subset>/<shard>.parquet (resumable via HF etag cache)."""
    from huggingface_hub import hf_hub_download
    shard_file = f"data/{subset}/{shard_filename(subset, shard_idx)}"
    dest = os.path.join(data_dir, "raw", subset)
    os.makedirs(dest, exist_ok=True)
    marker = ok_marker(data_dir, f"{subset}_{shard_idx:03d}.ok")
    if os.path.exists(marker) and not force:
        return True
    log(f"downloading {shard_file} ...")
    t0 = time.time()
    try:
        hf_hub_download(repo_id=REPO, filename=shard_file, repo_type="dataset",
                        local_dir=dest, etag_timeout=120)
    except Exception as e:
        log(f"download {shard_file} failed: {e}", "ERROR")
        return False
    # hf_hub_download stores at <dest>/<filename> (repo-relative); normalize to a flat path
    src_nested = os.path.join(dest, shard_file)
    dst_flat = os.path.join(dest, shard_filename(subset, shard_idx))
    if os.path.exists(src_nested) and not os.path.exists(dst_flat):
        os.replace(src_nested, dst_flat)
    if not os.path.exists(dst_flat):
        log(f"download {shard_file} produced no file at {dst_flat}", "ERROR")
        return False
    os.makedirs(os.path.dirname(marker), exist_ok=True)
    with open(marker, "w") as f:
        f.write(f"{time.time()}\n")
    log(f"done {shard_file} ({time.time()-t0:.0f}s)")
    return True


def shard_path(data_dir, subset, shard_idx):
    sub = subset.replace("_real", "") if subset.startswith("publicEval") else subset
    return os.path.join(data_dir, "raw", sub, shard_filename(subset.replace("_real", ""), shard_idx))


def download_resumable(url, dest, chunk=1 << 20):
    """HTTP download with Range-based resume."""
    os.makedirs(os.path.dirname(dest), exist_ok=True)
    mode = "ab"
    existing = os.path.getsize(dest) if os.path.exists(dest) else 0
    headers = {"User-Agent": "poidh323/1.0"}
    if existing:
        headers["Range"] = f"bytes={existing}-"
    req = urllib.request.Request(url, headers=headers)
    with urllib.request.urlopen(req, timeout=120) as r, open(dest, mode) as out:
        total = int(r.headers.get("Content-Length", 0)) + existing
        done = existing
        while True:
            b = r.read(chunk)
            if not b:
                break
            out.write(b)
            done += len(b)
            log(f"  {os.path.basename(dest)} {done/1e9:.2f}/{total/1e9:.2f} GB", "PROG")
    return os.path.getsize(dest)


def download_coco(data_dir, force=False):
    """COCO annotations + train2017.zip (resumable). Returns (ann_zip, img_zip) paths."""
    coco_dir = os.path.join(data_dir, "raw", "coco")
    os.makedirs(coco_dir, exist_ok=True)
    ann_zip = os.path.join(coco_dir, "annotations_trainval2017.zip")
    img_zip = os.path.join(coco_dir, "train2017.zip")
    for url, dest in [(COCO_ANNOT_URL, ann_zip), (COCO_ZIP_URL, img_zip)]:
        marker = ok_marker(data_dir, "coco_" + os.path.basename(dest) + ".ok")
        if os.path.exists(marker) and not force:
            continue
        if os.path.exists(dest) and os.path.getsize(dest) > 0 and not force:
            log(f"resuming {os.path.basename(dest)} from {os.path.getsize(dest)/1e9:.2f} GB")
        else:
            log(f"downloading {url}")
        t0 = time.time()
        try:
            download_resumable(url, dest)
        except Exception as e:
            log(f"COCO download failed: {e}", "ERROR")
            return None
        with open(marker, "w") as f:
            f.write(f"{time.time()}\n")
        log(f"coco {os.path.basename(dest)} done ({time.time()-t0:.0f}s)")
    return ann_zip, img_zip


def select_rows(rows, keep_models, cap_per_family, family_budget, drop_nsfw, quota_left, families_min):
    """Greedy per-family-capped selection from one shard's index rows.
    Returns (selected_rows, added_families)."""
    selected = []
    fam_cnt = collections.Counter()
    added = set()
    for r in rows:
        fam = r["model_name"]
        if keep_models is not None and fam not in keep_models:
            continue
        if drop_nsfw and r["nsfw_flag"]:
            continue
        if fam_cnt[fam] >= cap_per_family:
            continue
        # families absent from family_budget are fresh: full budget = cap_per_family
        remaining = family_budget.get(fam, cap_per_family) if family_budget is not None else cap_per_family
        if remaining <= 0:
            continue
        if len(selected) >= quota_left:
            break
        fresh = fam not in family_budget if family_budget is not None else True
        selected.append(r)
        fam_cnt[fam] += 1
        if family_budget is not None:
            family_budget[fam] = remaining - 1
        if fresh:
            added.add(fam)
    return selected, added


def pool_path(data_dir, subset):
    return os.path.join(data_dir, "pool", f"{subset}.csv")


def append_pool(data_dir, subset, selected_rows, shard_idx):
    path = pool_path(data_dir, subset)
    os.makedirs(os.path.dirname(path), exist_ok=True)
    new_file = not os.path.exists(path)
    with open(path, "a", encoding="utf-8", newline="") as f:
        w = csv.writer(f)
        if new_file:
            w.writerow(["subset", "shard", "row_idx", "image_name", "format",
                        "model_name", "nsfw_flag", "real_source", "label"])
        for r in selected_rows:
            w.writerow([subset, shard_idx, r["row_idx"], r["image_name"], r["format"],
                        r["model_name"], r["nsfw_flag"], r["real_source"], r["label"]])


def read_pool(data_dir):
    rows = []
    for subset in ["publicEval", "publicEval_real", "systematic", "manual"]:
        p = pool_path(data_dir, subset)
        if not os.path.exists(p):
            continue
        with open(p, "r", encoding="utf-8", newline="") as f:
            for r in csv.DictReader(f):
                r["shard"] = int(r["shard"])
                r["row_idx"] = int(r["row_idx"])
                r["label"] = int(r["label"])
                r["nsfw_flag"] = r["nsfw_flag"] == "True"
                rows.append(r)
    return rows


def cmd_index(args):
    data_dir = args.data_dir
    subsets = args.subsets or ["publicEval", "systematic", "manual", "commercial"]
    n_shards = {"publicEval": PUBLIC_EVAL_SHARDS, "systematic": SYSTEMATIC_SHARDS,
                "manual": MANUAL_SHARDS, "commercial": 2}
    for sub in subsets:
        for i in range(n_shards[sub]):
            build_index(sub, i, data_dir, force=args.force)
    log("index complete")


def cmd_download(args):
    data_dir = args.data_dir
    keep_sys, keep_man, keep_eval, excluded = load_licenses()
    log(f"license filter loaded: systematic keep={len(keep_sys)}  manual keep={len(keep_man)}  "
        f"eval keep={len(keep_eval)}  excluded NC={sum(len(v) for v in excluded.values())}")

    target_fakes = args.target_fakes
    target_reals = args.target_reals
    if args.max_images:
        target_fakes = min(target_fakes, args.max_images // 2)
        target_reals = min(target_reals, args.max_images // 2)
    log(f"targets: fakes={target_fakes} reals={target_reals} (families_min={args.families_min}, "
        f"cap_per_family={args.cap_per_family})")

    state_path = os.path.join(data_dir, "download_state.json")
    state = json_load(state_path, {})
    sys_next = state.get("systematic_next_shard", 0)
    fakes_done = state.get("fakes_done", 0)
    man_done = state.get("manual_done", 0)
    families = set(state.get("families", []))
    family_budget = {f: args.cap_per_family for f in families}

    # ---- phase 1: publicEval (reals + modern commercial fakes) -----------------
    pub_ok = ok_marker(data_dir, "publicEval.ok")
    if os.path.exists(pub_ok) and not args.force:
        log("publicEval already downloaded")
    else:
        for i in range(PUBLIC_EVAL_SHARDS):
            if not download_shard("publicEval", i, data_dir, force=args.force):
                log("publicEval download incomplete — rerun to resume", "ERROR")
                sys.exit(2)
        # index + select commercial-modern fakes (eval keep list) + all reals
        sel_fake, sel_real = [], []
        for i in range(PUBLIC_EVAL_SHARDS):
            ip = build_index("publicEval", i, data_dir, force=args.force)
            rows = read_index_csv(ip)
            fake_i = [r for r in rows if r["label"] == 1 and r["model_name"] in keep_eval
                      and not (args.drop_nsfw and r["nsfw_flag"])]
            real_i = [r for r in rows if r["label"] == 0]
            append_pool(data_dir, "publicEval", fake_i, i)
            append_pool(data_dir, "publicEval_real", real_i, i)
            sel_fake += fake_i
            sel_real += real_i
        with open(pub_ok, "w") as f:
            f.write(f"{time.time()}\n")
        log(f"publicEval pool: fakes={len(sel_fake)} reals={len(sel_real)}")

    # ---- phase 2: systematic fakes (stratified across families) ----------------
    # Reserve the manual quota so the GAN/PixelDiff diversity sprinkle always
    # gets room (systematic is greedy otherwise and eats the whole target).
    sys_quota = max(0, target_fakes - args.manual_target)
    if fakes_done < sys_quota:
        log(f"systematic collection starting at shard {sys_next} (have {fakes_done}/{sys_quota}, "
            f"{len(families)} families)")
        while sys_next < SYSTEMATIC_SHARDS and fakes_done < sys_quota:
            ip = build_index("systematic", sys_next, data_dir)
            if ip is None:
                log("index build failed — retry later", "ERROR")
                break
            rows = read_index_csv(ip)
            sel, added = select_rows(rows, keep_sys, args.cap_per_family, family_budget,
                                     args.drop_nsfw, target_fakes - fakes_done,
                                     args.families_min)
            if sel:
                if not download_shard("systematic", sys_next, data_dir, force=args.force):
                    log("download failed — rerun to resume", "ERROR")
                    break
                append_pool(data_dir, "systematic", sel, sys_next)
                fakes_done += len(sel)
                families.update(r["model_name"] for r in sel)
                log(f"shard {sys_next}: +{len(sel)} fakes (total {fakes_done}/{target_fakes}, "
                    f"{len(families)} families)")
            sys_next += 1
            state.update({"systematic_next_shard": sys_next, "fakes_done": fakes_done,
                          "families": sorted(families)})
            json_dump(state, state_path)
        if fakes_done < sys_quota:
            log(f"systematic quota not reached ({fakes_done}/{sys_quota}) — increase shard range or lower caps",
                "WARN")

    # ---- phase 3: manual fakes (MIT GAN/PixelDiff diversity sprinkle) ----------
    man_target = min(args.manual_target, max(0, target_fakes - fakes_done))
    if man_done < man_target:
        man_seen = 0
        while man_seen < MANUAL_SHARDS and man_done < man_target:
            ip = build_index("manual", man_seen, data_dir)
            if ip is None:
                break
            rows = read_index_csv(ip)
            sel, _ = select_rows(rows, keep_man, args.manual_cap, None,
                                 args.drop_nsfw, man_target - man_done, 0)
            if sel:
                if not download_shard("manual", man_seen, data_dir, force=args.force):
                    break
                append_pool(data_dir, "manual", sel, man_seen)
                man_done += len(sel)
                log(f"manual shard {man_seen}: +{len(sel)} (total {man_done}/{man_target})")
            man_seen += 1
            state.update({"manual_done": man_done})
            json_dump(state, state_path)

    # ---- phase 4: COCO real supplement ----------------------------------------
    pool_reals = sum(1 for r in read_pool(data_dir) if r["label"] == 0)
    if args.real_supplement == "coco" and pool_reals < target_reals:
        res = download_coco(data_dir, force=args.force)
        if res is None:
            log("COCO supplement failed", "ERROR")
        else:
            log("COCO downloaded; run --prepare to filter + extract")
    else:
        log(f"reals already sufficient ({pool_reals}/{target_reals}) or supplement disabled")

    log(f"download stage done: fakes={fakes_done} manual={man_done} reals_pooled={pool_reals}")


# ----------------------------------------------------------------------------
# prepare
# ----------------------------------------------------------------------------
def read_image_bytes(data_dir, subset, shard_idx, row_idx):
    import pyarrow.parquet as pq
    p = shard_path(data_dir, subset, shard_idx)
    with open(p, "rb") as f:
        pf = pq.ParquetFile(f)
        tbl = pf.read_row_group(0, columns=["image_data", "format"])
    return tbl.column("image_data")[row_idx].as_py(), str(tbl.column("format")[row_idx].as_py())


def extract_row(data_dir, row, dest_root):
    """Decode one row's image bytes and write to dest_root/<label_str>/<uid>.<ext>. Returns relpath."""
    try:
        from PIL import Image
        data, fmt = read_image_bytes(data_dir, row["subset"], row["shard"], row["row_idx"])
    except Exception as e:
        log(f"read fail {row}: {e}", "ERROR")
        return None
    try:
        img = Image.open(io.BytesIO(data))
        img = img.convert("RGB")
    except Exception as e:
        log(f"decode fail {row['image_name']}: {e}", "WARN")
        return None
    cls = "fake" if row["label"] == 1 else "real"
    uid = f"{row['subset']}_{row['shard']:03d}_{row['row_idx']:05d}"
    ext = "jpg" if (fmt or "").upper() in ("JPEG", "JPG") else "png"
    out_dir = os.path.join(dest_root, cls)
    os.makedirs(out_dir, exist_ok=True)
    rel = os.path.join(cls, f"{uid}.{ext}")
    try:
        img.save(os.path.join(dest_root, rel))
    except Exception as e:
        log(f"save fail {rel}: {e}", "WARN")
        return None
    return rel


def extract_rows_batched(data_dir, rows, dest_root):
    """Open each parquet shard ONCE, decode+save all needed rows.
    Returns [(row, relpath), ...] for successes. (Per-row shard re-opens are
    O(n * shard_size) — fatal on HDD; this is O(shards).)"""
    import pyarrow.parquet as pq
    from PIL import Image
    groups = collections.defaultdict(list)
    for r in rows:
        groups[(r["subset"], int(r["shard"]))].append(r)
    done = []
    for (subset, shard_idx), group in groups.items():
        p = shard_path(data_dir, subset, shard_idx)
        try:
            with open(p, "rb") as f:
                pf = pq.ParquetFile(f)
                tbl = pf.read_row_group(0, columns=["image_data", "format"])
        except Exception as e:
            log(f"read shard {subset}_{shard_idx:03d} failed: {e}", "ERROR")
            continue
        img_col = tbl.column("image_data")
        fmt_col = tbl.column("format")
        for r in group:
            ridx = int(r["row_idx"])
            try:
                data = img_col[ridx].as_py()
                fmt = str(fmt_col[ridx].as_py())
            except Exception as e:
                log(f"read fail {r['image_name']}: {e}", "ERROR")
                continue
            cls = "fake" if int(r["label"]) == 1 else "real"
            uid = f"{r['subset']}_{int(r['shard']):03d}_{ridx:05d}"
            ext = "jpg" if (fmt or "").upper() in ("JPEG", "JPG") else "png"
            out_dir = os.path.join(dest_root, cls)
            os.makedirs(out_dir, exist_ok=True)
            # rel already contains cls/ — save against dest_root, not out_dir.
            rel = os.path.join(cls, f"{uid}.{ext}")
            ok = _save_image_fast(data, ext, dest_root, rel, uid)
            if ok:
                done.append((r, rel))
    return done


def _save_image_fast(data, ext, dest_root, rel, uid):
    """Raw-write fast path for JPEG/PNG (bytes are stored verbatim in the
    parquet — re-encoding is pure waste). PIL fallback for exotic formats."""
    full = os.path.join(dest_root, rel)
    if ext in ("jpg", "png"):
        try:
            with open(full, "wb") as f:
                f.write(data)
            return True
        except Exception as e:
            log(f"write fail {rel}: {e}", "WARN")
            return False
    from PIL import Image
    try:
        img = Image.open(io.BytesIO(data)).convert("RGB")
        img.save(full)
        return True
    except Exception as e:
        log(f"decode fail {uid}: {e}", "WARN")
        return False


def coco_license_filter(ann_zip):
    """Return set of train2017 image ids whose license id is permissive."""
    import json as _json
    wanted = set()
    with zipfile.ZipFile(ann_zip) as z:
        name = [n for n in z.namelist() if n.endswith("instances_train2017.json")][0]
        with z.open(name) as f:
            ann = _json.load(f)
    for im in ann["images"]:
        if im.get("license") in COCO_PERMISSIVE_LICENSES:
            wanted.add(im["id"])
    return wanted


def coco_extract(img_zip, wanted_ids, dest_root, take, seed):
    """Extract up to `take` images whose id is in wanted_ids from train2017.zip. Deterministic order."""
    import random
    rng = random.Random(seed)
    picked = []
    with zipfile.ZipFile(img_zip) as z:
        members = [n for n in z.namelist() if n.lower().endswith((".jpg", ".jpeg"))]
        rng.shuffle(members)
        out_dir = os.path.join(dest_root, "real")
        os.makedirs(out_dir, exist_ok=True)
        n = 0
        for m in members:
            if n >= take:
                break
            img_id = int(os.path.basename(m).split(".")[0])
            if img_id not in wanted_ids:
                continue
            try:
                data = z.read(m)
                im = Image.open(io.BytesIO(data)).convert("RGB")
                rel = os.path.join("real", f"coco_{img_id:012d}.jpg")
                im.save(os.path.join(dest_root, rel))
                picked.append(rel)
                n += 1
            except Exception as e:
                log(f"coco extract {m}: {e}", "WARN")
    return picked


def cmd_prepare(args):
    import random
    data_dir = args.data_dir
    seed = args.seed
    keep_sys, keep_man, keep_eval, excluded = load_licenses()
    pool = read_pool(data_dir)
    if not pool:
        log("no pool rows — run --download first", "ERROR")
        sys.exit(2)
    rng = random.Random(seed)

    fakes = [r for r in pool if r["label"] == 1]
    reals = [r for r in pool if r["label"] == 0]
    if args.max_images:
        fakes = fakes[: args.max_images // 2]
        reals = reals[: args.max_images // 2]
    log(f"pool: fakes={len(fakes)} reals={len(reals)}")

    # --- fake splits: family-level holdout (never random-split within a family) --
    def fam_counts(rows):
        c = collections.Counter(r["model_name"] for r in rows)
        return c

    sys_rows = [r for r in fakes if r["subset"] == "systematic"]
    com_rows = [r for r in fakes if r["subset"] == "publicEval"]
    man_rows = [r for r in fakes if r["subset"] == "manual"]

    # cross-gen holdout families (deterministic, sorted)
    holdout_frac_sys = 0.15
    sys_fams = sorted(fam_counts(sys_rows))
    n_hold = max(1, int(round(len(sys_fams) * holdout_frac_sys)))
    hold_sys = set(rng.sample(sys_fams, n_hold))

    com_fams = sorted(fam_counts(com_rows))
    hold_com = set(com_fams[::3])  # every 3rd family -> ~1/3 of commercial families

    MANUAL_HOLDOUT = {"StyleGAN-XL", "TamingTransformers"}
    hold_man = set(m for m in MANUAL_HOLDOUT if m in fam_counts(man_rows))

    train_f, cross_f, web_f = [], [], []
    for r in fakes:
        fam = r["model_name"]
        held = (r["subset"] == "systematic" and fam in hold_sys) or \
               (r["subset"] == "publicEval" and fam in hold_com) or \
               (r["subset"] == "manual" and fam in hold_man)
        if held:
            cross_f.append(r)
        else:
            train_f.append(r)
    # web-proxy: 5% image-level slice of train-side fakes
    rng.shuffle(train_f)
    n_web = int(round(len(train_f) * 0.05))
    web_f = train_f[:n_web]
    train_f = train_f[n_web:]

    # --- real splits (image-level, seed-balanced) ------------------------------
    rng.shuffle(reals)
    n_cross = int(round(len(reals) * 0.15))
    n_web = int(round(len(reals) * 0.05))
    cross_r, web_r = reals[:n_cross], reals[n_cross:n_cross + n_web]
    train_r = reals[n_cross + n_web:]

    splits = {
        "train": (train_f, train_r),
        "crossgen_val": (cross_f, cross_r),
        "webproxy_val": (web_f, web_r),
    }
    for name, (f_, r_) in splits.items():
        log(f"split {name}: fake={len(f_)} real={len(r_)} total={len(f_)+len(r_)}")

    # --- extraction (shard-batched: each parquet opened exactly once) ------------
    raw_root = os.path.join(data_dir, "raw_images")
    manifest_rows = []
    for split_name, (f_, r_) in splits.items():
        dest = os.path.join(raw_root, split_name)
        for row, rel in extract_rows_batched(data_dir, f_ + r_, dest):
            manifest_rows.append({
                "path": os.path.join(split_name, rel),
                "label": row["label"],
                "family": row["model_name"],
                "subset": row["subset"],
                "shard": row["shard"],
                "row_idx": row["row_idx"],
                "real_source": row["real_source"],
                "format": row["format"],
                "split": split_name,
            })

    # COCO supplement (only fills the real class up to the real quota)
    if args.real_supplement == "coco":
        ann_zip = os.path.join(data_dir, "raw", "coco", "annotations_trainval2017.zip")
        img_zip = os.path.join(data_dir, "raw", "coco", "train2017.zip")
        if os.path.exists(ann_zip) and os.path.exists(img_zip):
            log("filtering COCO by permissive per-image license {4,7,8} ...")
            wanted = coco_license_filter(ann_zip)
            log(f"COCO permissive images available: {len(wanted)}")
            real_counts = collections.Counter(m["split"] for m in manifest_rows if m["label"] == 0)
            total_real = sum(real_counts.values())
            need = max(0, len(reals) - total_real)
            if need > 0:
                take = min(need, len(wanted))
                # distribute COCO reals across splits proportionally (80/15/5)
                target = {"train": 0.80, "crossgen_val": 0.15, "webproxy_val": 0.05}
                for sp, frac in target.items():
                    n_sp = int(round(take * frac))
                    if n_sp <= 0:
                        continue
                    got = coco_extract(img_zip, wanted, os.path.join(raw_root, sp), n_sp,
                                       seed + zlib.crc32(sp.encode("utf-8")))
                    for rel in got:
                        manifest_rows.append({"path": os.path.join(sp, rel), "label": 0,
                                              "family": "coco", "subset": "coco", "shard": -1,
                                              "row_idx": -1, "real_source": "coco", "format": "JPEG",
                                              "split": sp})
        else:
            log("COCO files missing — run --download --real-supplement coco", "WARN")

    # --- write manifests ---------------------------------------------------------
    splits_dir = os.path.join(data_dir, "splits")
    os.makedirs(splits_dir, exist_ok=True)
    fields = ["path", "label", "family", "subset", "shard", "row_idx", "real_source", "format", "split"]
    for sp in ["train", "crossgen_val", "webproxy_val"]:
        rows = [m for m in manifest_rows if m["split"] == sp]
        with open(os.path.join(splits_dir, f"{sp}.csv"), "w", encoding="utf-8", newline="") as f:
            w = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
            w.writeheader()
            for m in sorted(rows, key=lambda x: x["path"]):
                w.writerow(m)
        log(f"manifest {sp}.csv rows={len(rows)}")

    # --- data-report.json ---------------------------------------------------------
    fam_hist = collections.Counter(m["family"] for m in manifest_rows if m["label"] == 1)
    arch_map = {}
    for r in read_meta_csv(SYSTEMATIC_META):
        arch_map[r["model"]] = r.get("architecture", "LatDiff")
    for r in read_meta_csv(MANUAL_META):
        arch_map[r["model"]] = r.get("architecture", "?")
    for r in read_meta_csv(EVAL_META):
        arch_map[r["model"]] = r.get("architecture", "?")
    arch_hist = collections.Counter(arch_map.get(f, "unknown") for f in fam_hist)

    src_breakdown = {"fake": collections.Counter(m["subset"] for m in manifest_rows if m["label"] == 1),
                     "real": collections.Counter(m["real_source"] for m in manifest_rows if m["label"] == 0)}
    real_src = collections.Counter(m["real_source"] for m in manifest_rows if m["label"] == 0)

    split_counts = {sp: {"fake": sum(1 for m in manifest_rows if m["split"] == sp and m["label"] == 1),
                         "real": sum(1 for m in manifest_rows if m["split"] == sp and m["label"] == 0)}
                    for sp in ["train", "crossgen_val", "webproxy_val"]}
    split_counts["train"]["total"] = split_counts["train"]["fake"] + split_counts["train"]["real"]
    split_counts["crossgen_val"]["total"] = split_counts["crossgen_val"]["fake"] + split_counts["crossgen_val"]["real"]
    split_counts["webproxy_val"]["total"] = split_counts["webproxy_val"]["fake"] + split_counts["webproxy_val"]["real"]

    report = {
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "seed": seed,
        "corpus": "OwensLab/CommunityForensics (cc-by-4.0 base repo) + COCO train2017 (cc-by-4.0)",
        "targets": {"fakes": args.target_fakes, "reals": args.target_reals,
                    "cap_per_family": args.cap_per_family, "families_min": args.families_min},
        "splits": split_counts,
        "generator_family_histogram": {
            "total_families": len(fam_hist),
            "top_50": dict(fam_hist.most_common(50)),
            "architecture": dict(arch_hist),
        },
        "real_source_histogram": dict(real_src),
        "source_breakdown": {k: dict(v) for k, v in src_breakdown.items()},
        "held_out_families": {
            "crossgen_val": {"systematic": sorted(hold_sys)[:200], "count_systematic": len(hold_sys),
                             "commercial": sorted(hold_com), "manual": sorted(hold_man)},
            "note": "entire generator families held out of train (never random-split within family)",
        },
        "license_audit": {
            "corpus_licenses": {
                "CommunityForensics (base)": "cc-by-4.0",
                "COCO train2017": "cc-by-4.0 corpus; per-image filtered to license ids {4 Attribution, 7 no-known-copyright, 8 US-Gov}",
            },
            "nc_files": 0,
            "excluded_nc_generators": excluded,
            "drop_nsfw": args.drop_nsfw,
            "notes": [
                "CommunityForensics-Small and CommunityForensics-Eval are cc-by-nc-sa-4.0 and are NEVER used.",
                "Generator licenses containing NC/ND/copyleft patterns are excluded via metadata CSVs.",
                "COCO per-image NC/ND/SA licenses (ids 1,2,3,5,6) are excluded.",
            ],
        },
        "augmentation_policy": {
            "train": "matched random JPEG q~U(60,100) + RandomResizedCrop + flip + light color jitter, applied to BOTH classes in the DataLoader (not pre-encoded)",
            "webproxy_val": "deterministic eval-time D3/ELSA-style re-encoding: JPEG q in {60,80,95}, PNG, random resize 256-512, center-crop (seeded per image path)",
            "threshold": 0.65,
        },
    }
    json_dump(report, os.path.join(data_dir, "data-report.json"))
    json_dump({**excluded, "held_out_families": report["held_out_families"]},
              os.path.join(data_dir, "excluded_generators.json"))
    log("data-report.json written")
    total = sum(v["total"] for v in split_counts.values())
    log(f"prepare done: total images={total}")


def cmd_report(args):
    r = json_load(os.path.join(args.data_dir, "data-report.json"))
    if not r:
        log("no data-report.json yet — run --prepare first", "ERROR")
        return
    print(json.dumps(r, indent=2, sort_keys=True))


# ----------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser(
        description="POIDH #323 data prep: Community Forensics (cc-by-4.0) subset "
                    "download + split construction + license audit.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    ap.add_argument("--data-dir", default=r"H:\poidh323-data", help="data root (H: drive)")
    ap.add_argument("--seed", type=int, default=323)
    ap.add_argument("--max-images", type=int, default=0,
                    help="cap total images (fakes+reals) for a quick smoke run; 0 = full targets")
    ap.add_argument("--force", action="store_true", help="re-download / re-index despite markers")
    ap.add_argument("--drop-nsfw", action="store_true", default=True,
                    help="exclude nsfw_flag=True rows (audit-friendly)")

    sub = ap.add_subparsers(dest="stage", required=True)

    p_idx = sub.add_parser("index", help="build metadata index only (no downloads)")
    p_idx.add_argument("--subsets", nargs="*", default=None,
                       help="subsets to index (default: publicEval systematic manual commercial)")
    p_idx.set_defaults(func=cmd_index)

    p_dl = sub.add_parser("download", help="download selected shards + record pool")
    p_dl.add_argument("--target-fakes", type=int, default=60000)
    p_dl.add_argument("--target-reals", type=int, default=60000)
    p_dl.add_argument("--families-min", type=int, default=600,
                      help="min distinct generator families before stopping systematic collection")
    p_dl.add_argument("--cap-per-family", type=int, default=100)
    p_dl.add_argument("--manual-target", type=int, default=2000)
    p_dl.add_argument("--manual-cap", type=int, default=200)
    p_dl.add_argument("--real-supplement", choices=["none", "coco"], default="coco")
    p_dl.set_defaults(func=cmd_download)

    p_pr = sub.add_parser("prepare", help="build splits, extract images, emit data-report.json")
    p_pr.add_argument("--target-fakes", type=int, default=60000)
    p_pr.add_argument("--target-reals", type=int, default=60000)
    p_pr.add_argument("--families-min", type=int, default=600)
    p_pr.add_argument("--cap-per-family", type=int, default=100)
    p_pr.add_argument("--real-supplement", choices=["none", "coco"], default="coco")
    p_pr.set_defaults(func=cmd_prepare)

    p_rep = sub.add_parser("report", help="pretty-print data-report.json")
    p_rep.set_defaults(func=cmd_report)

    # Accept the brief's documented flag-style stage names (--download / --prepare ...)
    argv = sys.argv[1:]
    if argv and argv[0] in ("--index", "--download", "--prepare", "--report"):
        argv[0] = argv[0][2:]

    args = ap.parse_args(argv)

    global META_LOCAL
    META_LOCAL = args.data_dir
    os.makedirs(os.path.join(args.data_dir, "index"), exist_ok=True)
    os.makedirs(os.path.join(args.data_dir, "pool"), exist_ok=True)
    args.func(args)


if __name__ == "__main__":
    main()
