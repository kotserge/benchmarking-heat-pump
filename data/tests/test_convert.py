"""Converter core tests (offline).

Physics invariants on the real example datapoint, and full conversion roundtrips on
the synthetic step.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import sciml_data_schema as sds

from dataprep import channels, convert, general
from dataprep.labels import LABELS_DIRECTORY
from dataprep.manifest import Manifest, ManifestFile

# Committed real datapoint beside the tests (datasets/ is gitignored)
EXAMPLE_NPZ = Path(__file__).parent / "examples" / "Sim_1.npz"


# Channel-identity invariants on the committed real datapoint _______


@pytest.fixture(scope="module")
def example_inputs() -> np.ndarray:
    with np.load(EXAMPLE_NPZ) as data:
        return np.asarray(data["inputs"])


def test_example_darcy_channels_satisfy_index_space_darcy_law(example_inputs) -> None:
    """The published velocities equal ``-K * grad(h)`` with an *index-space* gradient."""
    conductivity = example_inputs[channels.by_name("conductivity").index]
    head = example_inputs[channels.by_name("hydraulic_head").index]
    vx = example_inputs[channels.by_name("darcy_velocity_x").index]
    vy = example_inputs[channels.by_name("darcy_velocity_y").index]

    np.testing.assert_allclose(vx, -conductivity * np.gradient(head, axis=0), rtol=1e-10)
    np.testing.assert_allclose(vy, -conductivity * np.gradient(head, axis=1), rtol=1e-10)


def test_example_well_channel_is_a_balanced_doublet(example_inputs) -> None:
    wells = example_inputs[channels.by_name("well_flow_rates").index]
    nonzero = wells[wells != 0]

    assert nonzero.size == 2  # step 1: one extraction + one injection well
    assert nonzero.sum() == pytest.approx(0.0)  # balanced flow rates


def test_example_static_channels_are_in_plausible_ranges(example_inputs) -> None:
    conductivity = example_inputs[channels.by_name("conductivity").index]
    thickness = example_inputs[channels.by_name("aquifer_thickness").index]

    assert conductivity.min() > 0
    assert thickness.min() > 0 and thickness.max() < 50  # Munich gravel aquifer


# Conversion roundtrips on the synthetic step _______


def _read(path: Path) -> sds.Dataset:
    dataset = sds.read_dataset(path)
    dataset.validate()
    return dataset


def test_convert_train_split_roundtrips(synthetic_raw_step, tmp_path: Path) -> None:
    raw = synthetic_raw_step()
    out = convert.convert_split(
        raw_dir=raw,
        split_dir="training_data",
        with_labels=True,
        out_path=tmp_path / "train.h5",
        dataset_name="synthetic_train",
        provenance_base={"source_doi": "doi:10/TEST"},
    )
    dataset = _read(out)

    # Fields carry the mapped roles, extent flags, and float32 dtype.
    by_name = {f.name: f for f in dataset.fields}
    temperature = by_name[channels.TEMPERATURE.name]
    assert temperature.role == "state" and temperature.data.shape[1] == convert.N_SNAPSHOTS
    assert temperature.data.dtype == np.float32
    conductivity = by_name["conductivity"]
    assert conductivity.role == "coefficient" and not conductivity.time_varying
    wells = by_name["well_flow_rates"]
    assert wells.role == "forcing" and not wells.time_varying

    # Values survive the float32 stream: trajectory 2's conductivity equals Sim_2's.
    with np.load(raw / "training_data" / "Sim_2.npz") as sim:
        np.testing.assert_array_equal(
            conductivity.data[2],
            sim["inputs"][channels.by_name("conductivity").index].astype(np.float32),
        )
        np.testing.assert_array_equal(temperature.data[2], sim["labels"].astype(np.float32))

    # The injection series (value == 5-day index) resamples to day/5 at each snapshot.
    flow = by_name[convert.INJECTION_FLOW_FIELD]
    assert not flow.sample_varying and not flow.dim_varying and flow.time_varying
    np.testing.assert_array_equal(flow.data, dataset.coords["time"] // 5)

    # Series stats span the *raw* series, so the day-0 value (index 0) is inside [min, max]
    flow_stats = dataset.normalization[convert.INJECTION_FLOW_FIELD]
    assert flow_stats.min is not None and float(flow_stats.min) == 0.0
    assert flow_stats.max is not None and float(flow_stats.max) == 730.0

    # Normalization: official min/max carried, mean/std accumulated over the pass.
    stats = dataset.normalization["conductivity"]
    assert stats.min is not None and float(stats.min) == -100.0
    expected_mean = np.concatenate(
        [np.load(raw / "training_data" / f"Sim_{i}.npz")["inputs"][0].ravel() for i in range(3)]
    ).astype(np.float32)
    assert float(stats.mean) == pytest.approx(float(expected_mean.mean()), rel=1e-5)

    # Provenance records the source pin, the caveat, and the raw series.
    assert dataset.provenance["source_doi"] == "doi:10/TEST"
    assert "index-space" in dataset.provenance["darcy_unit_caveat"]
    assert len(dataset.provenance["injection_flow_series_raw"]) > 100
    assert "Sim_0.npz" in dataset.provenance["datapoints"]


def test_convert_test_split_has_no_state(synthetic_raw_step, tmp_path: Path) -> None:
    dataset = _read(
        convert.convert_split(
            raw_dir=synthetic_raw_step(),
            split_dir="test_data",
            with_labels=False,
            out_path=tmp_path / "test.h5",
            dataset_name="synthetic_test",
        )
    )

    roles = {f.name: f.role for f in dataset.fields}
    assert channels.TEMPERATURE.name not in roles
    assert dataset.n_trajectories == 2
    assert set(roles.values()) == {"coefficient", "forcing"}


def test_convert_last4_keeps_only_the_final_year(synthetic_raw_step, tmp_path: Path) -> None:
    dataset = _read(
        convert.convert_split(
            raw_dir=synthetic_raw_step(),
            split_dir="training_data",
            with_labels=True,
            out_path=tmp_path / "last4.h5",
            dataset_name="synthetic_last4",
            snapshots="last4",
        )
    )

    np.testing.assert_array_equal(dataset.coords["time"], [3305, 3395, 3485, 3575])
    temperature = next(f for f in dataset.fields if f.name == channels.TEMPERATURE.name)
    assert temperature.data.shape[1] == 4


# Labeled test split (hidden labels joined by name) _______


def _convert_test_labeled(raw: Path, tmp_path: Path, **kwargs) -> Path:
    return convert.convert_split(
        raw_dir=raw,
        split_dir="test_data",
        with_labels=True,
        labels_dir=LABELS_DIRECTORY,
        snapshots="last4",
        out_path=tmp_path / "test_labeled.h5",
        dataset_name="synthetic_test_labeled",
        **kwargs,
    )


def test_convert_test_labeled_joins_hidden_labels_by_name(
    synthetic_raw_step, tmp_path: Path
) -> None:
    raw = synthetic_raw_step(hidden_labels=True)
    dataset = _read(_convert_test_labeled(raw, tmp_path))

    # The final-year axis, with temperature present and paired per trajectory.
    np.testing.assert_array_equal(dataset.coords["time"], [3305, 3395, 3485, 3575])
    temperature = next(f for f in dataset.fields if f.name == channels.TEMPERATURE.name)
    assert temperature.role == "state" and temperature.data.shape == (2, 4, 4, 6)
    assert temperature.data.dtype == np.float32
    with np.load(raw / LABELS_DIRECTORY / "Sim_1.npz") as sim:
        np.testing.assert_array_equal(temperature.data[1], sim["labels"].astype(np.float32))

    # Inputs still come from the test datapoints themselves.
    conductivity = next(f for f in dataset.fields if f.name == "conductivity")
    with np.load(raw / "test_data" / "Sim_1.npz") as sim:
        np.testing.assert_array_equal(
            conductivity.data[1],
            sim["inputs"][channels.by_name("conductivity").index].astype(np.float32),
        )

    # Temperature carries the official reporting range, like the train split.
    stats = dataset.normalization[channels.TEMPERATURE.name]
    assert stats.min is not None and float(stats.min) == 5.0
    assert stats.max is not None and float(stats.max) == 15.0


def test_convert_test_labeled_requires_the_final_year_axis(
    synthetic_raw_step, tmp_path: Path
) -> None:
    # The hidden labels ship only the evaluated final year; snapshots='all' raises.
    with pytest.raises(ValueError, match="last4"):
        convert.convert_split(
            raw_dir=synthetic_raw_step(hidden_labels=True),
            split_dir="test_data",
            with_labels=True,
            labels_dir=LABELS_DIRECTORY,
            snapshots="all",
            out_path=tmp_path / "bad.h5",
            dataset_name="synthetic_bad",
        )


def test_convert_test_labeled_rejects_a_mismatched_label_set(
    synthetic_raw_step, tmp_path: Path
) -> None:
    """A missing label file raises before conversion, even under a limit that skips it."""
    raw = synthetic_raw_step(hidden_labels=True)
    (raw / LABELS_DIRECTORY / "Sim_1.npz").unlink()

    with pytest.raises(ValueError, match="Sim_1.npz"):
        _convert_test_labeled(raw, tmp_path, limit=1)


def test_convert_test_labeled_rejects_full_axis_label_files(
    synthetic_raw_step, tmp_path: Path
) -> None:
    # A label file with all 40 snapshots signals a layout change upstream.
    raw = synthetic_raw_step(hidden_labels=True)
    rng = np.random.default_rng(9)
    np.savez(
        raw / LABELS_DIRECTORY / "Sim_0.npz",
        labels=rng.normal(10.0, 1.0, (convert.N_SNAPSHOTS, 4, 6)),
    )

    with pytest.raises(ValueError, match="labels shape"):
        _convert_test_labeled(raw, tmp_path)


def _manifest(files: tuple[ManifestFile, ...], version: str = "3") -> Manifest:
    return Manifest("doi:10/TEST", "https://darus.invalid", version, files)


def test_convert_step_test_labeled_pins_the_labels_archive(
    synthetic_raw_step, tmp_path: Path
) -> None:
    manifest = _manifest((ManifestFile("test_inputs.zip", "test_data", 1, 10, "aa"),))
    labels_manifest = _manifest(
        (ManifestFile("test_labels_hidden.zip", "", 2, 20, "bb"),), version="4.0"
    )

    outputs = convert.convert_step(
        step="step9",
        manifest=manifest,
        raw_dir=synthetic_raw_step(hidden_labels=True),
        out_dir=tmp_path,
        splits=("test_labeled",),
        snapshots="last4",
        labels_manifest=labels_manifest,
    )

    assert outputs == [tmp_path / "step9_test_labeled.h5"]
    dataset = _read(outputs[0])
    assert dataset.provenance["source_labels_dataset_version"] == "4.0"
    archives = dataset.provenance["source_archives"]
    assert "test_labels_hidden.zip" in archives and "bb" in archives
    assert "test_inputs.zip" in archives


def test_convert_step_test_labeled_without_labels_manifest_fails(
    synthetic_raw_step, tmp_path: Path
) -> None:
    with pytest.raises(ValueError, match="labels manifest"):
        convert.convert_step(
            step="step9",
            manifest=_manifest((ManifestFile("test_inputs.zip", "test_data", 1, 10, "aa"),)),
            raw_dir=synthetic_raw_step(hidden_labels=True),
            out_dir=tmp_path,
            splits=("test_labeled",),
            snapshots="last4",
        )


def test_convert_limit_restricts_trajectories(synthetic_raw_step, tmp_path: Path) -> None:
    dataset = _read(
        convert.convert_split(
            raw_dir=synthetic_raw_step(),
            split_dir="training_data",
            with_labels=True,
            out_path=tmp_path / "limited.h5",
            dataset_name="synthetic_limited",
            limit=1,
        )
    )
    assert dataset.n_trajectories == 1


def test_convert_rejects_malformed_datapoints(synthetic_raw_step, tmp_path: Path) -> None:
    raw = synthetic_raw_step()

    # A NaN in one datapoint's inputs aborts the whole conversion with ValueError.
    with np.load(raw / "training_data" / "Sim_1.npz") as sim:
        inputs, labels = np.asarray(sim["inputs"]), np.asarray(sim["labels"])
    inputs[0, 0, 0] = np.nan
    np.savez(raw / "training_data" / "Sim_1.npz", inputs=inputs, labels=labels)

    with pytest.raises(ValueError, match="non-finite"):
        convert.convert_split(
            raw_dir=raw,
            split_dir="training_data",
            with_labels=True,
            out_path=tmp_path / "bad.h5",
            dataset_name="synthetic_bad",
        )
    assert not (tmp_path / "bad.h5").exists()  # the writer never leaves a partial file


def test_discover_datapoints_sorts_numerically(tmp_path: Path) -> None:
    for i in (0, 2, 10):
        np.savez(tmp_path / f"Sim_{i}.npz", inputs=np.zeros(1))
    names = [p.name for p in convert.discover_datapoints(tmp_path)]
    assert names == ["Sim_0.npz", "Sim_2.npz", "Sim_10.npz"]

    with pytest.raises(FileNotFoundError):
        convert.discover_datapoints(tmp_path / "empty")


# Streaming statistics _______


def test_running_stats_accumulate_across_chunks() -> None:
    # Chunked accumulation must equal one-shot numpy stats, min/max included.
    values = np.arange(-7.0, 12.0)
    stats = convert.RunningStats()
    stats.update(values[:5])
    stats.update(np.empty(0))  # empty chunks are a no-op, not a poisoned min/max
    stats.update(values[5:])

    norm = stats.normalization(None)
    np.testing.assert_allclose(norm.mean, values.mean(), rtol=1e-6)
    np.testing.assert_allclose(norm.std, values.std(), rtol=1e-6)
    assert norm.min is not None and norm.max is not None
    np.testing.assert_allclose(norm.min, values.min())
    np.testing.assert_allclose(norm.max, values.max())


def test_running_stats_official_range_takes_precedence() -> None:
    # Published min/max replace the computed range.
    stats = convert.RunningStats()
    stats.update(np.asarray([1.0, 2.0]))

    official = general.ChannelStats(min=-100.0, max=100.0)
    norm = stats.normalization(official)
    assert norm.min is not None and norm.max is not None
    np.testing.assert_allclose(norm.min, -100.0)
    np.testing.assert_allclose(norm.max, 100.0)


def test_running_stats_empty_fails() -> None:
    with pytest.raises(ValueError, match="no data accumulated"):
        convert.RunningStats().normalization(None)
