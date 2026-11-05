"""Shared fixtures for the offline tests.

Provides a tiny synthetic raw step for the converter tests and an httpx transport
that serves bytes with HTTP-Range semantics.
"""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path

import httpx
import numpy as np
import pytest
import yaml

from dataprep import channels, convert, general
from dataprep.labels import LABELS_DIRECTORY


def range_transport(payload: bytes) -> httpx.MockTransport:
    """Build a transport serving ``payload`` like a Range-capable static file server."""

    def handle(request: httpx.Request) -> httpx.Response:
        header = request.headers.get("Range")
        if header is None:
            return httpx.Response(200, content=payload)
        start, end = (int(part) for part in header.removeprefix("bytes=").split("-"))
        return httpx.Response(206, content=payload[start : end + 1])

    return httpx.MockTransport(handle)


# Small, fixed synthetic grid; the label axis must be the real 40 snapshots.
NX, NY = 4, 6
N_TRAIN, N_TEST = 3, 2


def _write_general(general_dir: Path) -> None:
    general_dir.mkdir(parents=True)

    # dataset_info.yaml with the upstream key naming (spaces included).
    info = {
        "inputs": [ch.label for ch in channels.INPUT_CHANNELS],
        "labels": [channels.TEMPERATURE.label],
        "spatial domain": {"nx": NX, "ny": NY, "res_x": 2.0, "res_y": 2.0},
        "timeresolution [d]": 18.25,
        "timesteps": [3305, 3395, 3485, 3575],
    }
    (general_dir / general.DATASET_INFO_FILE).write_text(yaml.safe_dump(info, sort_keys=False))

    # Official min/max per channel; synthetic but structurally identical to DaRUS.
    stats = {
        "Inputs": {
            ch.label: {"index": ch.index, "min": -100.0 - ch.index, "max": 100.0 + ch.index}
            for ch in channels.INPUT_CHANNELS
        },
        "Labels": {channels.TEMPERATURE.label: {"index": 0, "min": 5.0, "max": 15.0}},
    }
    (general_dir / general.NORMALIZATION_INFO_FILE).write_text(yaml.safe_dump(stats))

    # Injection series equal to its 5-day sample index: a resample at day d reads back d/5
    index_series = np.arange(general.INJECTION_SERIES_LENGTH, dtype=np.float32)
    np.save(general_dir / general.FLOW_SERIES_FILE, index_series)
    np.save(general_dir / general.TEMPERATURE_SERIES_FILE, -index_series)


def _write_datapoints(directory: Path, count: int, *, with_labels: bool, seed: int) -> None:
    directory.mkdir(parents=True)
    rng = np.random.default_rng(seed)
    for i in range(count):
        inputs = rng.normal(size=(channels.N_INPUT_CHANNELS, NX, NY))
        if with_labels:
            labels = rng.normal(10.0, 1.0, size=(convert.N_SNAPSHOTS, NX, NY))
            np.savez(directory / f"Sim_{i}.npz", inputs=inputs, labels=labels)
        else:
            np.savez(directory / f"Sim_{i}.npz", inputs=inputs)


def _write_label_files(directory: Path, count: int, *, seed: int) -> None:
    """Write labels-only npz files as the hidden-labels archive ships them.

    One float64 file per test datapoint, holding the evaluated final year only.
    """
    directory.mkdir(parents=True)
    rng = np.random.default_rng(seed)
    n_final_year = len(convert.SNAPSHOT_DAYS_PER_YEAR)
    for i in range(count):
        np.savez(directory / f"Sim_{i}.npz", labels=rng.normal(10.0, 1.0, (n_final_year, NX, NY)))


@pytest.fixture
def synthetic_raw_step(tmp_path: Path) -> Callable[..., Path]:
    """Provide a factory that builds a tiny raw step tree (general + train + test).

    ``build(hidden_labels=True)`` also writes the ingested hidden-labels directory
    beside the test split.
    """

    def build(*, hidden_labels: bool = False) -> Path:
        raw = tmp_path / "raw_step"
        _write_general(raw / "general")
        _write_datapoints(raw / "training_data", N_TRAIN, with_labels=True, seed=1)
        _write_datapoints(raw / "test_data", N_TEST, with_labels=False, seed=2)
        if hidden_labels:
            _write_label_files(raw / LABELS_DIRECTORY, N_TEST, seed=3)
        return raw

    return build
