"""The channel registry is internally consistent and raises KeyError on unknowns."""

import pytest

from dataprep import channels


def test_indices_are_contiguous_and_ordered() -> None:
    assert [c.index for c in channels.INPUT_CHANNELS] == list(range(channels.N_INPUT_CHANNELS))


def test_names_and_labels_are_unique() -> None:
    names = [c.name for c in channels.INPUT_CHANNELS]
    labels = [c.label for c in channels.INPUT_CHANNELS]
    assert len(set(names)) == len(names)
    assert len(set(labels)) == len(labels)


def test_lookups_roundtrip() -> None:
    for channel in channels.INPUT_CHANNELS:
        assert channels.by_index(channel.index) is channel
        assert channels.by_name(channel.name) is channel
        assert channels.by_label(channel.label) is channel


def test_unknown_lookups_raise() -> None:
    with pytest.raises(KeyError):
        channels.by_index(channels.N_INPUT_CHANNELS)
    with pytest.raises(KeyError):
        channels.by_name("nope")
    with pytest.raises(KeyError):
        channels.by_label("nope")


def test_temperature_is_the_time_varying_state() -> None:
    assert channels.TEMPERATURE.role == "state"
    assert channels.TEMPERATURE.time_varying
    assert all(not c.time_varying for c in channels.INPUT_CHANNELS)
