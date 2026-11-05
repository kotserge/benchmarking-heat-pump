"""The general/ parsers read the real Step-1 metadata and reject tampered files."""

from pathlib import Path

import numpy as np
import pytest

from dataprep import channels, general

FIXTURES = Path(__file__).parent / "fixtures" / "step1_general"


def test_read_dataset_info_step1() -> None:
    info = general.read_dataset_info(FIXTURES / general.DATASET_INFO_FILE)

    assert (info.nx, info.ny) == (320, 1280)
    assert info.res_x == pytest.approx(1.9843260188087775)
    assert info.res_y == pytest.approx(1.9960906958561375)
    assert info.eval_snapshot_days == (3305, 3395, 3485, 3575)


def test_dataset_info_rejects_reordered_channels(tmp_path: Path) -> None:
    # Swap the first two channel labels: the registry no longer describes the file.
    original = (FIXTURES / general.DATASET_INFO_FILE).read_text()
    tampered = original.replace(channels.INPUT_CHANNELS[0].label, "PLACEHOLDER").replace(
        channels.INPUT_CHANNELS[1].label, channels.INPUT_CHANNELS[0].label, 1
    )

    bad = tmp_path / general.DATASET_INFO_FILE
    bad.write_text(tampered)
    with pytest.raises(ValueError, match="do not match the registry"):
        general.read_dataset_info(bad)


def test_read_normalization_info_step1() -> None:
    stats = general.read_normalization_info(FIXTURES / general.NORMALIZATION_INFO_FILE)

    # Every registered channel has stats, keyed by canonical name.
    assert set(stats.inputs) == {c.name for c in channels.INPUT_CHANNELS}

    # Spot-check against the committed fixture values.
    assert stats.inputs["conductivity"].max == pytest.approx(9295.076171875)
    assert stats.inputs["well_flow_rates"].min == pytest.approx(-3032.0)
    assert stats.temperature.min == pytest.approx(5.654506915437448)
    assert stats.temperature.max == pytest.approx(14.98526125778932)


def test_normalization_info_rejects_wrong_index(tmp_path: Path) -> None:
    original = (FIXTURES / general.NORMALIZATION_INFO_FILE).read_text()

    bad = tmp_path / general.NORMALIZATION_INFO_FILE
    bad.write_text(original.replace("index: 2", "index: 4"))
    with pytest.raises(ValueError, match="registry says"):
        general.read_normalization_info(bad)


def test_load_injection_series_step1() -> None:
    flow = general.load_injection_series(FIXTURES / general.FLOW_SERIES_FILE)
    temperature = general.load_injection_series(FIXTURES / general.TEMPERATURE_SERIES_FILE)

    assert flow.shape == temperature.shape == (general.INJECTION_SERIES_LENGTH,)
    assert flow.dtype == temperature.dtype == np.float32
    assert flow.min() >= 1.0  # normed flow profile never drops below its baseline
    assert abs(temperature).max() == pytest.approx(5.0, abs=0.01)  # the ±5 K injection ΔT


def test_load_injection_series_rejects_wrong_shape(tmp_path: Path) -> None:
    bad = tmp_path / "series.npy"
    np.save(bad, np.zeros((10, 2)))
    with pytest.raises(ValueError, match="expected injection series"):
        general.load_injection_series(bad)


def test_resolve_general_dir_prefers_the_nested_layout(tmp_path: Path) -> None:
    # Step 1's published shape: general.zip carries an inner general/ folder.
    nested = tmp_path / "general"
    nested.mkdir()
    (nested / general.DATASET_INFO_FILE).write_text("{}")
    assert general.resolve_general_dir(tmp_path) == nested


def test_resolve_general_dir_accepts_the_flat_layout(tmp_path: Path) -> None:
    # Step 2's published shape: the same files flat at the archive root.
    (tmp_path / general.DATASET_INFO_FILE).write_text("{}")
    assert general.resolve_general_dir(tmp_path) == tmp_path


def test_resolve_general_dir_raises_when_unfetched(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError, match="is the step fetched"):
        general.resolve_general_dir(tmp_path)
