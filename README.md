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

## Install (load unpacked)

1. `npm run build`
2. Open `chrome://extensions`
3. Enable **Developer mode** (top-right toggle)
4. Click **Load unpacked**
5. Select the `dist/` directory
6. Pin the extension and visit any page with images

### First-run model setup (one-time)

The extension needs a model artifact. **The model file is git-ignored**
(`*.onnx` in `.gitignore`) — it is NOT part of this repository and must be
provided by the maintainer, exactly as the bounty requires ("fully
reproducible from source" refers to the extension code; the weights are a
separate artifact, no benchmark hashes are hardcoded).

1. Export/convert the trained classifier to ONNX (fp16 or int8, ≤60 MB,
   single input `float32[1,3,224,224]`, single output: 2-class softmax
   `[natural, ai]` or 1-logit sigmoid) and drop it at
   `src/assets/model.onnx`.
2. Rebuild: `npm run build` (the vite plugin bundles it as
   `dist/assets/model.onnx`).
3. Reload the extension (`chrome://extensions` → reload icon) — the service
   worker copies the model into IndexedDB on first warmup.

For development, `src/model-config.ts` `MODEL_URL` plus the `NETWORK_ENABLED`
kill-switch in `src/bootstrap-model.ts` enable a one-time remote fetch that is
also cached in IndexedDB. After that the network is never touched again —
verify with the audit gate and by disabling the network after setup.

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

MIT — see [LICENSE](./LICENSE). Replace `TODO_AUTHOR` with the copyright
holder before publishing. This project is original work; no GPL code is
incorporated.
