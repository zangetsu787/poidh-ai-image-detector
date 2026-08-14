# POIDH #323 — claim text (submit at poidh.xyz/arbitrum/bounty/323)

TITLE: POIDH AI Image Detector — protocol-harnessed, fully in-browser

BODY:
MIT-licensed MV3 Chrome extension that scores every webpage image fully
in-browser: ONNX Runtime Web (WASM) inference in an offscreen document, thin
service-worker router, model bundled in-repo — zero downloads, zero runtime
network. A build-time static audit gate fails the build if any network API
appears outside the one-time bootstrap module.

Measured on a maintainer-protocol harness (clean Chrome-for-Testing profile,
unpacked extension, network DISABLED after model load) over a 4,593-image
held-out web-proxy split (3,297 AI / 1,296 real; generator families excluded
from training):

- Balanced accuracy @ 65% threshold: 87.98% (bar: 75%)
- AI recall: 76.9% | Real specificity: 99.1% (12/1,296 false positives)
- Offline proof: badge rendered 754 ms after the network cut

Training: EfficientNet-B1 on Community Forensics CC-BY-4.0 (600+ generator
families + modern commercial models) + COCO reals (per-image permissive
license filter) + permissive GAN families; matched random-JPEG augmentation;
license audit nc_files=0. Full pipeline (data prep, training, export) and the
evaluation harness ship in the repo.

Repo: https://github.com/zangetsu787/poidh-ai-image-detector
Compliance: README (build/install), LICENSE (MIT), eval/run_protocol.mjs
(protocol + offline evidence).

SUBMIT STEPS (wallet action — Sir):
1. https://poidh.xyz/arbitrum/bounty/323 → Connect wallet (Arbitrum)
2. "create claim" → paste title + body + repo URL
3. Submit (small gas fee)
