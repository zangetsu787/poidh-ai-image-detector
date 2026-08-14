# TensorBoard telemetry (ml/train.py)

Launch (view live or after a run):
  env -u PYTHONPATH ./.venv/Scripts/python.exe -m tensorboard.main --logdir runs/tb --port 6006
Then open http://localhost:6006

Each training run writes its logs to `ml/runs/tb/<run_id>/` (one subdir per run_id), so multiple
runs coexist side-by-side and can be compared in the TensorBoard UI. Disabled per-run with `--no-tb`.

Scalar groups logged:
  train/loss        — per-step BCEWithLogitsLoss
  train/lr          — optimizer LR (every 50 steps)
  train/grad_norm   — global grad norm after backward (every 50 steps)
  sys/gpu_mem_mb    — peak CUDA memory allocated, MB (every 50 steps)
  val/*             — crossgen val: bacc_thr, bacc_sel, coverage, auc (per eval epoch)
  webproxy/*        — web-proxy val: bacc_thr, bacc_sel, coverage (per eval epoch)
