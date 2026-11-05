"""The lazy StepFile reader and the invertible Normalizer."""

from __future__ import annotations

import pickle

import numpy as np
import pytest
from conftest import N_STEPS, N_TRAJ, SERIES_FIELDS, SNAPSHOT_DAYS

from ml.data.stepfile import Normalizer, StepFile


def test_metadata_and_role_routing(make_step_file) -> None:
    path, _ = make_step_file(with_state=True)
    sf = StepFile(path)

    assert sf.n_trajectories == N_TRAJ
    assert sf.state_fields == ["temperature"]
    assert sf.static_input_fields == ["conductivity", "hydraulic_head", "well_flow_rates"]
    assert sf.series_fields == SERIES_FIELDS
    np.testing.assert_array_equal(sf.snapshot_days, SNAPSHOT_DAYS)


def test_test_split_has_no_state(make_step_file) -> None:
    path, _ = make_step_file(with_state=False)
    sf = StepFile(path)

    assert sf.state_fields == []
    assert sf.static_input_fields == ["conductivity", "hydraulic_head", "well_flow_rates"]


def test_lazy_reads_match_written_arrays(make_step_file) -> None:
    path, arrays = make_step_file(with_state=True)
    sf = StepFile(path)

    np.testing.assert_array_equal(sf.read("conductivity", 2), arrays["conductivity"][2])
    np.testing.assert_array_equal(sf.read("temperature", 1), arrays["temperature"][1])
    np.testing.assert_array_equal(sf.read("temperature", 1, 3), arrays["temperature"][1, 3])
    np.testing.assert_array_equal(sf.series("injection_flow_norm"), arrays["injection_flow_norm"])


def test_read_rejects_invalid_requests(make_step_file) -> None:
    path, _ = make_step_file(with_state=True)
    sf = StepFile(path)

    with pytest.raises(KeyError):
        sf.read("nope", 0)
    with pytest.raises(ValueError, match="not sample-varying"):
        sf.read("injection_flow_norm", 0)
    with pytest.raises(IndexError):
        sf.read("temperature", N_TRAJ)
    with pytest.raises(ValueError, match="no time axis"):
        sf.read("conductivity", 0, 1)


def test_day0_values_come_from_provenance(make_step_file) -> None:
    path, arrays = make_step_file(with_state=True)
    sf = StepFile(path)

    assert sf.day0_value("injection_flow_norm") == pytest.approx(float(arrays["_raw_flow"][0]))
    assert sf.day0_value("injection_temperature") == pytest.approx(float(arrays["_raw_temp"][0]))
    with pytest.raises(KeyError):
        sf.day0_value("conductivity")


def test_pickle_drops_and_reopens_the_handle(make_step_file) -> None:
    path, arrays = make_step_file(with_state=True)
    sf = StepFile(path)
    sf.read("temperature", 0)  # force the handle open

    clone: StepFile = pickle.loads(pickle.dumps(sf))
    np.testing.assert_array_equal(clone.read("temperature", 0, 0), arrays["temperature"][0, 0])


def test_normalizer_minmax_matches_official_mapping(make_step_file) -> None:
    path, arrays = make_step_file(with_state=True)
    sf = StepFile(path)
    norm = sf.normalizer("minmax")

    values = arrays["conductivity"][0]
    stats = sf.stats["conductivity"]
    assert stats.min is not None and stats.max is not None
    expected = (values - np.float32(stats.min)) / np.float32(stats.max - stats.min)

    normalized = norm.apply("conductivity", values)
    np.testing.assert_allclose(normalized, expected, rtol=1e-6)
    assert normalized.min() > 0.0 and normalized.max() < 1.0  # fixture widens the range
    np.testing.assert_allclose(norm.invert("conductivity", normalized), values, rtol=1e-5)


def test_normalizer_zscore_roundtrip(make_step_file) -> None:
    path, arrays = make_step_file(with_state=True)
    sf = StepFile(path)
    norm = sf.normalizer("zscore")

    values = arrays["temperature"][0]
    roundtrip = norm.invert("temperature", norm.apply("temperature", values))
    np.testing.assert_allclose(roundtrip, values, rtol=1e-4)


def test_normalizer_rejects_invalid_stats_and_strategy() -> None:
    from ml.data.stepfile import FieldStats

    with pytest.raises(ValueError, match="no min/max"):
        Normalizer({"f": FieldStats(mean=0.0, std=1.0, min=None, max=None)}, "minmax")
    with pytest.raises(ValueError, match="degenerate scale"):
        Normalizer({"f": FieldStats(mean=0.0, std=0.0, min=0.0, max=1.0)}, "zscore")
    with pytest.raises(ValueError, match="unsupported normalization strategy"):
        Normalizer({}, "nope")  # type: ignore[arg-type]  # deliberate bad input

    norm = Normalizer({})
    with pytest.raises(KeyError):
        norm.apply("unknown", np.zeros(1))


def test_series_covers_all_snapshots(make_step_file) -> None:
    path, _ = make_step_file(with_state=True)
    sf = StepFile(path)
    for name in SERIES_FIELDS:
        assert sf.series(name).shape == (N_STEPS,)


def test_normalizer_none_is_the_identity(make_step_file) -> None:
    """Check that the ``none`` strategy is an exact identity in both directions."""
    path, _ = make_step_file(with_state=True)
    sf = StepFile(path)
    normalizer = sf.normalizer("none")

    values = sf.read("temperature", 0)
    np.testing.assert_array_equal(normalizer.apply("temperature", values), values)
    np.testing.assert_array_equal(normalizer.invert("temperature", values), values)
    assert normalizer.strategy == "none"

    # An unknown field still raises.
    with pytest.raises(KeyError, match="no normalization statistics"):
        normalizer.apply("not_a_field", values)


def test_normalizer_rejects_an_unknown_strategy(make_step_file) -> None:
    path, _ = make_step_file(with_state=True)
    with pytest.raises(ValueError, match="unsupported normalization strategy"):
        StepFile(path).normalizer("standardize")  # type: ignore[arg-type]
