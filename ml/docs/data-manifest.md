# POIDH #323 — Data Manifest: Community Forensics subset selection

**Status**: verified against HF Hub API + parquet footer reads (no bulk download performed).
**Date**: 2026-08-13. **Prepared by**: subagent build run.
**Corpus license requirement**: training images must come from CC-BY-4.0 / MIT licensed corpora. **Zero** NC-licensed files in the training subset.

---

## 1. CRITICAL CORRECTION to the planning brief

The brief assumed **CommunityForensics-Small** is the "paired with redistributable-license reals" subset of the CC-BY-4.0 base corpus. **This is wrong.** Verified via HF API (`/api/datasets/OwensLab/CommunityForensics-Small`) and the dataset card:

| Repo | License (HF API) | Size | Contains reals? |
|---|---|---|---|
| `OwensLab/CommunityForensics` (base) | **cc-by-4.0** ✅ | 1,082 GB / 2,760,270 rows / 284 files | **Yes — inside `data/publicEval/` (25,918 reals)** |
| `OwensLab/CommunityForensics-Small` | **cc-by-nc-sa-4.0** ❌ | 260 GB / ~356k rows / 188 shards | Yes (278k reals) — **FORBIDDEN (NC)** |
| `OwensLab/CommunityForensics-Eval` | **cc-by-nc-sa-4.0** ❌ | ~small | Yes — **FORBIDDEN (NC)** |

**Resolution**: the base (CC-BY-4.0) repo itself contains the license-compliant paired reals inside the `PublicEval` split (see §4). We train from the base repo only. This satisfies the brief's intent (permissive core corpus + redistributable reals) without touching any NC-licensed artifact.

---

## 2. Base repo structure (verified file tree, no download)

```
data/
  systematic/  192 shards  HFCF_Systematic_0..191.parquet   780.2 GB  (1,919,493 rows)
  manual/       78 shards  HFCF_Manual_0..77.parquet        257.5 GB  (774,023 rows)
  publicEval/    6 shards  HFCF_PublicEval_0..5.parquet      27.7 GB  (51,836 rows)
  commercial/    2 shards  HFCF_Commercial_0..1.parquet      16.6 GB  (14,918 rows)
  metadata/      3 CSVs    systematic/manual/eval_set_metadata.csv  (<1 MB total, already downloaded to H:\poidh323-data\meta)
  Real/          1 CSV     laion_commfor_train_subset_2M.csv 322 MB (URL list only — not needed)
```

**Parquet schema (12 cols)**: `image_name, format, resolution, mode, image_data, model_name, nsfw_flag, prompt, real_source, subset, split, label` (1=fake, 0=real). `-Small` adds `architecture`.

**Critical structural fact (verified empirically)**: every shard is a **single row group** (~10,000 rows), and `image_data` is ~99.99% of the shard's compressed bytes (3,535,792,093 / 3,536,396,087 bytes in `HFCF_Systematic_35`). Consequences:
- Column-projected reads (`pq.ParquetFile.read(columns=[...non-image cols...])` over `HfFileSystem`) fetch **only metadata**: a 3.5 GB shard's metadata reads in ~3 s (~600 KB of HTTP range requests). → **Full 2.76M-row index is buildable without downloading the 1.08 TB.**
- Because there is exactly 1 row group per shard, there is **no row-level fetch**; to obtain image bytes for selected rows you must download whole shards. → selection is shard-wise.

**License metadata (verified from the 3 CSVs)**:
- `systematic_set_metadata.csv`: **4,763 models, 100% `LatentDiff`**; only **33 models (0.7%) carry NC-licensed strings** (`cc-by-nc-*`) → excludable by name. Dominant license: creativeml-openrail-m (4,044).
- `manual_set_metadata.csv`: 19 models (12 GAN / 3 PixelDiff / 2 LatentDiff / 2 Other). **MIT-licensed keep list (11)**: BigGAN, Gansformer, GigaGAN, Glide, Guided Diffusion, ProjectedGAN, StyleGAN-XL, StyleSAN, StyleSwin, TamingTransformers, VQ Diffusion. **Excluded (8)**: CIPS, DeepFloyd (IF license), DiT (CC BY-NC), Latent Flow Matching (AGPL-3.0, copyleft), ProGAN (CC BY-NC), StyleGAN2 / 2-ADA / 3 (NVIDIA-Source-NC).
- `eval_set_metadata.csv`: 22 rows / 21 models (11 Commercial, 6 LatentDiffusion, 2 GAN, 2 PixelDiffusion, 1 Other). **Excluded (3 NC)**: FLUX-dev, stable_cascade, DFGAN. Kept commercial families: MidjourneyV5_1/V5_2/V6_1, DALL-E 2/3, Firefly_Image2/3, Imagen3, IdeogramV1/V2, FLUX-schnell (Apache-2.0), GALIP (MIT), kandinsky_2_2 (Apache-2.0), Hourglass (MIT), DeciDiffusion_V2, LCM_lora_ssd1b/sdv15/sdxl, Kvikontent_midjourney_v6 (OpenRAIL++).

---

## 3. Where the reals live (verified)

`label=0` rows exist **only** in `data/publicEval/` (systematic & manual shards are 100% label=1 — verified `HFCF_Systematic_0`, `HFCF_Manual_0/1`). Per-shard label counts (projected read):

| Shard | label=1 | label=0 (reals) | real_source of reals |
|---|---|---|---|
| PublicEval_0 | 4,948 | 3,692 | LAION |
| PublicEval_1 | 3,978 | 4,662 | LAION |
| PublicEval_2 | 4,074 | 4,565 | LAION |
| PublicEval_3 | 4,640 | 3,999 | LAION, RAISE |
| PublicEval_4 | 4,278 | 4,361 | RAISE |
| PublicEval_5 | 4,000 | 4,639 | RAISE, coco, ffhq, imagenet |
| **Total** | **25,918** | **25,918** | |

These reals are redistributed under the repo's **cc-by-4.0** license (authors' explicit "license-compliant redistribution" pairing). Provenance is LAION / RAISE / COCO / FFHQ / ImageNet; `data-report.json` records the per-source histogram. The publicEval fakes are **modern commercial generators** (Midjourney V5/V6, DALL·E 2/3, Firefly, Imagen3, Ideogram, FLUX-schnell, LCM, GALIP, kandinsky, Hourglass, DeciDiffusion) — the closest public proxies for the private-benchmark distribution, which is why they are *trained on* (not held out entirely), with ~40% of commercial-fake families held out for cross-gen validation.

### Real-class supplement (to reach 60k reals): COCO train2017, CC-BY-4.0
- Reals available in-repo: **25,918**. Shortfall to 60k: **~34k**.
- **COCO train2017** (official corpus license CC-BY-4.0; annotations `instances_train2017.json` is itself CC-BY-4.0). Per-image Flickr licenses are **filtered to permissive IDs {4 Attribution, 7 no-known-copyright/PD, 8 US Government}** (≈40-45% of 118k ≈ 47-53k eligible) — NC (1,2) and ND/SA (3,5,6) images excluded → audit stays "zero NC".
- HF mirror check: `detection-datasets/coco` hosts 40 train parquet shards (~19 GB) but carries **no license tag** and no per-image license field, so prep.py downloads the **official** `train2017.zip` (18 GB) + annotations (241 MB) from cocodataset.org and filters locally. Open Images mirrors (`xuwangyin/openimages-ood-350k`, `Noename/OpenImagesV7-ControlNet-Gray`) are **empty stubs** (README only) — unusable. CIFAKE HF mirrors: `yanbax/CIFAKE_autotrain_compatible` is **MIT** but 32×32, single-generator (SD1.4) → **not training material**; recorded for eval-side reference only.

---

## 4. Selected subset plan (full run, no caps)

**Fakes (60,000, label=1)** — all from base repo, all non-NC generators:
- **~54,000 systematic** (`LatentDiff`): sequential shard collection (shard index 0→191), skipping the 33 NC-licensed generators, **cap 100 images per generator family**, stop when ≥ 54k fakes **and** ≥ 600 distinct families collected (~25-30 shards ≈ 90-105 GB).
- **~3,000 manual** (MIT GAN/PixelDiff family): collect only shards containing keep-list models (~1-3 shards ≈ 4-10 GB).
- **~3,000 commercial-modern** from publicEval fakes (minus FLUX-dev/stable_cascade/DFGAN rows).

**Reals (60,000, label=0)**:
- **25,918** publicEval reals (cc-by-4.0 repo).
- **~34,000** COCO train2017 images passing the permissive per-image license filter (18 GB zip + 241 MB annotations).

**Total download ≈ 145-160 GB** on H:\poidh323-data (3.6 TB free). PublicEval shards are downloaded once and serve both classes.

## 5. Splits (built by `--prepare`, augmentation applied in DataLoader — not pre-encoded)
- **train**: seen generator families (systematic ~85%, commercial-modern ~60%, manual keep-list minus held-out).
- **crossgen_val**: **entire held-out generator families** — deterministic ~15% of systematic families (by family), ~40% of commercial-modern families (e.g. MidjourneyV6_1, DALL·E3, Firefly_Image3...), 2 manual families (StyleGAN-XL, TamingTransformers), reals held out image-wise to preserve class balance (real images have no generator; reals are split randomly with seed). **Never random-split within a family** — in-distribution scores lie.
- **webproxy_val**: held-out ~5% slice of both classes from train-side data (image-level), re-encoded at eval time by a **deterministic** D3/ELSA-style pipeline — random JPEG q ∈ {60,80,95}, PNG re-encode, random resize 256-512, center-crop — seeded per image path (identical pipeline shared by train.py and export_check.py).
- **Training augmentation (matched, both classes)**: random JPEG quality U(60,100) + RandomResizedCrop + horizontal flip + light color jitter; balanced sampler; label 1=fake. Verified decision from research: matched JPEG aug recovers >11 pp cross-generator accuracy vs raw-pixel training.

## 6. CLI usage (full run, run in background by owner)
```bash
env -u PYTHONPATH python3 H:\poidh323-data\prep.py --download --target-fakes 60000 --target-reals 60000 --families-min 600 --cap-per-family 100 --real-supplement coco
env -u PYTHONPATH python3 H:\poidh323-data\prep.py --prepare
```
Smoke: append `--max-images 2000`. Manifest artifacts: `H:\poidh323-data\index\*`, `pool\*.csv`, `splits\{train,crossgen_val,webproxy_val}.csv`, `data-report.json`, `excluded_generators.json`, `raw_images\{train,crossgen_val,webproxy_val}\{fake,real}\*.{png,jpg}`.
