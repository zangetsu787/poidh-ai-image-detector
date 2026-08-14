# -*- coding: utf-8 -*-
"""Standalone TensorBoard event-file smoke test.

Writes two scalars via SummaryWriter, closes, then reads them back with
EventAccumulator and asserts they exist with the expected values. No GPU,
no training, no venv pollution — safe to run anytime.
"""
import os
import sys
import tempfile
import shutil

from torch.utils.tensorboard import SummaryWriter
from tensorboard.backend.event_processing.event_accumulator import EventAccumulator


def main():
    tmp = tempfile.mkdtemp(prefix="tb_smoke_")
    try:
        log_dir = os.path.join(tmp, "run")
        writer = SummaryWriter(log_dir=log_dir)
        writer.add_scalar("train/loss", 0.1234, global_step=0)
        writer.add_scalar("train/lr", 0.001, global_step=0)
        writer.close()

        ea = EventAccumulator(log_dir)
        ea.Reload()
        tags = ea.Tags().get("scalars", [])
        assert "train/loss" in tags, f"missing train/loss; got {tags}"
        assert "train/lr" in tags, f"missing train/lr; got {tags}"

        loss_vals = ea.Scalars("train/loss")
        lr_vals = ea.Scalars("train/lr")
        assert len(loss_vals) == 1, f"expected 1 loss point, got {len(loss_vals)}"
        assert len(lr_vals) == 1, f"expected 1 lr point, got {len(lr_vals)}"
        assert abs(loss_vals[0].value - 0.1234) < 1e-6, f"loss value {loss_vals[0].value}"
        assert abs(lr_vals[0].value - 0.001) < 1e-9, f"lr value {lr_vals[0].value}"

        print("PASS: event-file round-trip OK "
              f"(tags={sorted(tags)} loss={loss_vals[0].value} lr={lr_vals[0].value})")
        return 0
    except AssertionError as e:
        print(f"FAIL: {e}")
        return 1
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


if __name__ == "__main__":
    sys.exit(main())
