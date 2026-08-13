#!/usr/bin/env bash
# POIDH #323 — create ml/.venv with torch cu126 (Windows git-bash).
# Usage: bash install-venv.sh
# IMPORTANT: always run the training stack with `env -u PYTHONPATH` first —
# a Hermes-venv numpy leak breaks plain python3 on this host.
set -euo pipefail
cd "$(dirname "$0")"

if [ ! -d .venv ]; then
  env -u PYTHONPATH python3 -m venv .venv
fi
PY=.venv/Scripts/python.exe
[ -x "$PY" ] || PY=.venv/bin/python

"$PY" -m pip install --upgrade pip wheel setuptools -q
"$PY" -m pip install torch==2.12.0+cu126 torchvision==0.27.0+cu126 \
  --extra-index-url https://download.pytorch.org/whl/cu126
"$PY" -m pip install timm==1.0.27 onnx onnxscript onnxruntime pillow pandas pyyaml numpy -q

"$PY" - <<'EOF'
import torch, torchvision, timm, onnx, onnxruntime, PIL, pandas, yaml, numpy
print("torch", torch.__version__, "cuda_available", torch.cuda.is_available())
print("torchvision", torchvision.__version__)
print("timm", timm.__version__, "| onnx", onnx.__version__, "| ort", onnxruntime.__version__)
print("ALL IMPORTS OK")
EOF
