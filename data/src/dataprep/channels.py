"""Canonical channel semantics of the published npz datapoints.

The six input channels of a ``Sim_<i>.npz`` are anonymous arrays; their identity is
fixed by the datasets' ``general/dataset_info.yaml`` and cross-checked against the
explicit ``index`` entries in ``normalization_info.yaml``. This module is the single
source of truth for channel indices; the rest of the pipeline imports them from here.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

# Schema roles this pipeline assigns (a subset of sciml_data_schema's Role vocabulary).
Role = Literal["state", "forcing", "coefficient"]


@dataclass(frozen=True)
class Channel:
    """One physical quantity of a datapoint and how it maps into the schema.

    ``index`` is the position in the npz array; ``label`` is the upstream name used by
    the DaRUS metadata files; ``name`` is the canonical snake_case field name we store
    in the schema; ``time_varying`` is the extent flag the field gets on conversion
    (all inputs are static, only the temperature label varies in time).
    """

    index: int
    name: str
    label: str
    unit: str
    role: Role
    time_varying: bool


# Input channels by npz index; the Darcy channels' "m/d" values are scaled by the cell size
INPUT_CHANNELS: tuple[Channel, ...] = (
    Channel(0, "conductivity", "Conductivity [m/d]", "m/d", "coefficient", time_varying=False),
    Channel(
        1,
        "hydraulic_head",
        "Hydraulic Head (t0) [m a.s.l.]",
        "m a.s.l.",
        "coefficient",
        time_varying=False,
    ),
    Channel(
        2, "aquifer_thickness", "Aquifer Thickness (t0) [m]", "m", "coefficient", time_varying=False
    ),
    Channel(
        3,
        "darcy_velocity_x",
        "Darcy Velocity in x (t0) [m/d]",
        "m/d",
        "coefficient",
        time_varying=False,
    ),
    Channel(
        4,
        "darcy_velocity_y",
        "Darcy Velocity in y (t0) [m/d]",
        "m/d",
        "coefficient",
        time_varying=False,
    ),
    Channel(
        5,
        "well_flow_rates",
        "Wells: Max Flow Rates [m^3/d]",
        "m^3/d",
        "forcing",
        time_varying=False,
    ),
)

N_INPUT_CHANNELS = len(INPUT_CHANNELS)

# The single output quantity (index 0 of the npz ``labels`` array).
TEMPERATURE = Channel(
    0,
    "temperature",
    "Temperature (timedependent) [degree C]",
    "degree C",
    "state",
    time_varying=True,
)


def by_index(index: int) -> Channel:
    """Look up the input channel at npz position ``index``.

    Parameters
    ----------
    index
        Position in the npz ``inputs`` array; must lie in ``[0, N_INPUT_CHANNELS)``.

    Returns
    -------
    Channel
        The channel at that position.

    Raises
    ------
    KeyError
        If ``index`` is out of range.
    """
    if not 0 <= index < N_INPUT_CHANNELS:
        raise KeyError(f"unsupported input channel index: {index}")
    return INPUT_CHANNELS[index]


def by_name(name: str) -> Channel:
    """Look up the input channel by its canonical schema field name.

    Parameters
    ----------
    name
        Canonical snake_case field name, e.g. ``"conductivity"``.

    Returns
    -------
    Channel
        The matching channel.

    Raises
    ------
    KeyError
        If no input channel has that name.
    """
    for channel in INPUT_CHANNELS:
        if channel.name == name:
            return channel
    raise KeyError(f"unsupported input channel name: {name!r}")


def by_label(label: str) -> Channel:
    """Look up the input channel by its upstream DaRUS metadata label.

    Parameters
    ----------
    label
        Label as written in ``dataset_info.yaml``, e.g. ``"Conductivity [m/d]"``.

    Returns
    -------
    Channel
        The matching channel.

    Raises
    ------
    KeyError
        If no input channel has that label.
    """
    for channel in INPUT_CHANNELS:
        if channel.label == label:
            return channel
    raise KeyError(f"unsupported input channel label: {label!r}")
