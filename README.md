# POIDH AI Image Detector

Chrome Manifest V3 extension that detects AI-generated images **fully in-browser**.
Built for [POIDH bounty #323](https://poidh.xyz/arbitrum/bounty/323).

- **All inference in-browser** — ONNX Runtime Web (WASM), no cloud, no backend.
- **One-time model download at setup, then 100% offline** — model bytes are
  cached in IndexedDB; after bootstrap the extension performs **zero network
  I/O** (enforced by a build-time audit gate, see below).
- **Automatic analysis** — a content script watches every page's `<img>` and
  CSS `background-image` elements and sends downscaled image data to the
  service worker for scoring.
- **Confidence score per image** — a badge is drawn on each analyzed image and
  the popup lists every result for the current tab.
- **MIT licensed** — see [LICENSE](./LICENSE).

## Architecture

```
┌─────────────┐   data URL (≤512px)   ┌──────────────────────┐
│ content.ts  │ ────────────────────▶ │ sw.ts (MV3 SW)       │
│ (page)      │ ◀──────────────────── │  FIFO inference queue │
└─────────────┘   {score, calibrated} │  └▶ inference.ts      │
                                      │       (ORT WASM)      │
                                      │  └▶ bootstrap-model.ts│
                                      │       (IndexedDB)     │
                                      └──────────┬───────────┘
                                                 │ chrome.storage.local
                                                 ▼
                                      ┌──────────────────────┐
                                      │ popup.html/ts        │
                                      │ (per-tab score list) │
                                      └──────────────────────┘
```

| File | Role |
|---|---|
| `src/sw.ts` | MV3 service worker; message hub, FIFO inference queue, per-tab result store |
| `src/inference.ts` | ONNX Runtime Web session wrapper; 224×224 RGB mean/std preprocessing; probability + calibrated flag |
| `src/bootstrap-model.ts` | **Only module allowed to touch the network** — one-time model fetch → IndexedDB, then never again (kill-switch flag `NETWORK_ENABLED`) |
| `src/content.ts` | MutationObserver over `<img>`/CSS backgrounds; canvas downscale; debounced sends; badge overlay |
| `src/popup.html` / `src/popup.ts` | Per-image confidence list for the active tab |
| `src/types.ts` | Shared message/storage types |
| `src/model-config.ts` | Model path, input size, normalization, EP selection |
| `tools/audit-network.mjs` | **Zero-network static audit gate** (runs in `npm run build`) |
| `eval/test-page.html` | Local smoke-test page (open with `file://` or a static server) |

## Zero-network audit gate

`tools/audit-network.mjs` statically scans every file under `src/` for
network-capable APIs — `fetch(`, `XMLHttpRequest`, `WebSocket(`,
`navigator.sendBeacon(`, `importScripts(`, `EventSource(` — and **fails the
build** if any appear outside the single whitelisted module
`src/bootstrap-model.ts` (the one-time model bootstrap).

```
$ npm run build
✓ built in 4.2s
✓ Zero-network audit passed: 14 file(s) scanned in src/, no network APIs outside src/bootstrap-model.ts.
```

Add `fetch(` anywhere else and the build refuses to produce a `dist/`:

```
$ npm run build
✗ NETWORK AUDIT VIOLATION: fetch( in src/sw.ts (1 occurrence(s))
✗ Zero-network audit FAILED: ...
```

This makes the "internet disabled after initial model load" requirement
mechanically enforceable from source.

## Requirements

- Node.js ≥ 20.19
- Chrome ≥ 124 (WebGPU in MV3 service workers; WASM works on older but 124 is
  the tested floor)
- ~15 MB of `node_modules` for onnxruntime-web

## Build

```bash
cd G:\poidh-ai-image-detector
npm install
npm run build
```

`npm run build` runs `vite build` (multi-entry: `dist/background.js`,
`dist/content.js`, `dist/popup.html` + `dist/popup.js`, plus onnxruntime-web's
WASM copied into `dist/ort/`) and then the network audit gate.

Artifacts land in `dist/`:

```
dist/
├── background.js          # MV3 service worker (module)
├── content.js             # content script (IIFE)
├── popup.html, popup.js   # action popup
├── chunks/                # shared chunks (inference core)
├── assets/                # model.onnx (when present at build time)
└── ort/                   # onnxruntime-web WASM + glue (local, no CDN)
```

### Model artifact (in-repo)

The trained model ships in this repository at `src/assets/model.onnx`
(EfficientNet-B1, 224×224 input, 2-class logits, fp32, ~26 MB). The
`npm run build` pipeline bundles it into `dist/assets/model.onnx`; the
extension copies it into IndexedDB on first warmup and then performs zero
network I/O. **No downloads at setup are needed** (the bounty permits a
one-time download; bundling is the stricter offline superset).

**Provenance & reproduction:** trained with `ml/train.py` on the
[Community Forensics](https://huggingface.co/datasets/OwensLab/CommunityForensics)
corpus (CC-BY-4.0, 600+ generator families + modern commercial models,
excluded NC generators audited to `nc_files=0`) plus COCO train2017 reals
(per-image permissive license filter) and permissive GAN families, with
matched random-JPEG augmentation on both classes. Full pipeline in `ml/`:
`prep.py` (data), `train.py` (training), `export.py` (ONNX), `dashboard.py`
(live training view).

### Benchmark (in-extension, maintainer-protocol)

`eval/run_protocol.mjs` mirrors the bounty's evaluation protocol: clean
Chrome-for-Testing profile, unpacked extension, internet **disabled** after
model load, per-image confidence at the 65% threshold.

On the held-out web-proxy split (4,593 images: 3,297 AI / 1,296 real,
generator families excluded from training, never seen by the model):

```
balanced accuracy @ 0.65:  87.98%   (bar: 75%)
AI recall (sensitivity):   76.9%
real specificity:          99.1%   (12 false positives / 1,296 real photos)
offline proof:             PASS — badge rendered 754 ms after network cut
```

Run it: `node eval/run_protocol.mjs --dir H:/poidh323-data/raw_images --manifest eval/webproxy-manifest.json --batch-size 150`
(the split manifests ship in `ml/splits/`; point `--dir` at the dataset root).

## Install (load unpacked)

1. `npm run build`
2. Open `chrome://extensions`
3. Enable **Developer mode** (top-right toggle)
4. Click **Load unpacked**
5. Select the `dist/` directory
6. Pin the extension and visit any page with images

### Verify zero network (maintainer checklist)

1. Clean Chrome profile, install extension, load a page with images.
2. Confirm badges appear (model bootstrap happened).
3. Disable the network (Wi-Fi off / airplane mode) and reload the page.
4. Badges still appear, popup still lists scores → **passes** (all inference
   is local; `chrome://extensions` → service worker shows no failed fetches).

## Smoke test

Open `eval/test-page.html` (double-click, or serve it) — three neutral
data-URI images (solid colors, no copyrighted photos) exercise the
content-script pipeline: badge overlays appear within a second or two, and
the popup lists them for that tab.

## Configuration (`src/model-config.ts`)

| Key | Default | Meaning |
|---|---|---|
| `MODEL_URL` | `''` | Optional one-time remote model URL (dev only; off by default) |
| `BUNDLED_MODEL` | `model.onnx` | Asset name in `src/assets/` |
| `INPUT_SIZE` | `224` | Classifier input size |
| `MEAN` / `STD` | ImageNet | RGB normalization |
| `CALIBRATION_THRESHOLD` | `0.7` | Score confidence band |
| `EP` | `wasm` | `'wasm'` (default) or `'webgpu'` (opt-in; Chrome 124+) |
| `NUM_THREADS` | `1` | **Must stay 1** — `SharedArrayBuffer` is blocked on `chrome-extension://`, so threaded WASM cannot initialize |

## License

MIT — see [LICENSE](./LICENSE). Original work; no GPL code incorporated.
Training corpus licenses are documented in `ml/docs/data-manifest.md`.
