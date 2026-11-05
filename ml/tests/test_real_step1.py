"""Smoke against the real local Step-1 subset (skipped when the files are absent).

Also logs dataloader throughput (samples/s) at INFO without asserting on it; show it
with ``pytest --log-cli-level=INFO``.
"""

from __future__ import annotations

import logging
import time
from pathlib import Path

import numpy as np
import pytest

from ml.data import batch as b
from ml.data.steady import SteadyStateDataModule
from ml.data.stepfile import StepFile
from ml.data.windows import WindowedDataModule

DATASETS = Path(__file__).resolve().parents[2] / "datasets" / "heat-pumps"
TRAIN_H5 = DATASETS / "step1_train.h5"
TEST_H5 = DATASETS / "step1_test.h5"

logger = logging.getLogger(__name__)

# Full stored timeline; a `convert.snapshots=last4` dev subset skips this module
FULL_SNAPSHOTS = 40


def _is_full_timeline() -> bool:
    if not (TRAIN_H5.exists() and TEST_H5.exists()):
        return False
    return StepFile(TRAIN_H5).snapshot_days.shape[0] == FULL_SNAPSHOTS


pytestmark = pytest.mark.skipif(
    not _is_full_timeline(),
    reason=(
        "full-timeline local Step-1 files not present (run `just fetch`/`just prep`; "
        "a convert.snapshots=last4 subset is skipped, not failed)"
    ),
)


def test_steady_view_on_real_step1() -> None:
    dm = SteadyStateDataModule(TRAIN_H5, TEST_H5, seed=0, split_seed=0, batch_size=2)
    dm.setup()

    sample = next(iter(dm.train_dataloader()))
    assert sample[b.KEY_INPUTS].shape[1:] == (6, 320, 1280)
    assert sample[b.KEY_TARGET].shape[1:] == (4, 320, 1280)

    # Official min/max stats are global, so normalized real data sits inside [0, 1].
    for key in (b.KEY_INPUTS, b.KEY_TARGET):
        values = sample[key].numpy()
        assert values.min() >= -0.01 and values.max() <= 1.01

    predict = next(iter(dm.predict_dataloader()))
    assert b.KEY_TARGET not in predict


def test_windowed_view_on_real_step1() -> None:
    dm = WindowedDataModule(TRAIN_H5, TEST_H5, seed=0, split_seed=0, batch_size=2, t_in=1, t_out=1)
    dm.setup()

    sample = next(iter(dm.train_dataloader()))
    assert sample[b.KEY_STATE_IN].shape[1:] == (1, 320, 1280)
    assert sample[b.KEY_INJECTION_FLOW].shape[1:] == (2,)

    seed_sample = next(iter(dm.predict_dataloader()))
    assert seed_sample[b.KEY_INJECTION_FLOW].shape[1:] == (41,)  # day 0 + 40 snapshots
    assert seed_sample[b.KEY_SNAPSHOT_DAYS][0, 0] == 0.0

    # The virtual background frame is constant 10 degC in normalized units.
    background = seed_sample[b.KEY_STATE_IN][0, 0].numpy()
    assert np.allclose(background, background.flat[0])


def test_report_throughput() -> None:
    dm = SteadyStateDataModule(TRAIN_H5, seed=0, split_seed=0, batch_size=1)
    dm.setup()
    loader = dm.train_dataloader()

    start = time.perf_counter()
    n = 0
    for _ in range(3):
        for _ in loader:
            n += 1
    elapsed = time.perf_counter() - start

    sf = StepFile(TRAIN_H5)
    logger.info(
        "[throughput] steady view, %s: %.1f samples/s (%d samples in %.2fs, single worker)",
        sf.dataset_name,
        n / elapsed,
        n,
        elapsed,
    )
