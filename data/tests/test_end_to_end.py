"""End-to-end offline smoke: synthetic raw step -> convert_step -> readable files."""

from __future__ import annotations

import json
from pathlib import Path

import sciml_data_schema as sds

from dataprep import channels, convert
from dataprep.manifest import Manifest, ManifestFile


def _fake_manifest() -> Manifest:
    return Manifest(
        doi="doi:10/E2E",
        dataverse_url="https://example.org",
        version="7",
        files=(
            ManifestFile("training_inputs_and_labels.zip", "training_data", 1, 100, "aa" * 16),
            ManifestFile("test_inputs.zip", "test_data", 2, 50, "bb" * 16),
        ),
    )


def test_convert_step_emits_both_splits(synthetic_raw_step, tmp_path: Path) -> None:
    out_dir = tmp_path / "out"
    outputs = convert.convert_step(
        step="stepX",
        manifest=_fake_manifest(),
        raw_dir=synthetic_raw_step(),
        out_dir=out_dir,
    )

    assert [path.name for path in outputs] == ["stepX_train.h5", "stepX_test.h5"]

    train = sds.read_dataset(out_dir / "stepX_train.h5")
    test = sds.read_dataset(out_dir / "stepX_test.h5")
    train.validate()
    test.validate()

    # The default storage filters reach the datasets.
    import h5py

    with h5py.File(out_dir / "stepX_train.h5", "r") as f:
        temperature = f["t0_fields/temperature"]
        assert isinstance(temperature, h5py.Dataset)
        assert temperature.compression == "gzip"
        assert temperature.compression_opts == 1
        assert temperature.shuffle is True

    # Split semantics: labels only in train; both carry the six input fields.
    assert channels.TEMPERATURE.name in train.present_fields
    assert channels.TEMPERATURE.name not in test.present_fields
    for dataset in (train, test):
        for channel in channels.INPUT_CHANNELS:
            assert channel.name in dataset.present_fields

    # Provenance pins each split to its own source archives.
    assert train.dataset_name == "heat_pumps_stepX_train"
    assert train.provenance["source_dataset_version"] == "7"
    assert json.loads(train.provenance["source_archives"]) == {
        "training_inputs_and_labels.zip": "aa" * 16
    }
    assert json.loads(test.provenance["source_archives"]) == {"test_inputs.zip": "bb" * 16}


def test_convert_step_rejects_unknown_split(synthetic_raw_step, tmp_path: Path) -> None:
    import pytest

    with pytest.raises(ValueError, match="unsupported split"):
        convert.convert_step(
            step="stepX",
            manifest=_fake_manifest(),
            raw_dir=synthetic_raw_step(),
            out_dir=tmp_path,
            splits=("validation",),
        )
