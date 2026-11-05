"""The canonical batch: the one interface every architecture adapter consumes.

A sample is a flat ``dict[str, torch.Tensor]``; the default collate prepends the
batch axis. All field tensors are float32 and **normalized** with the file's shipped
statistics (min-max (0,1) by default, matching the official normalization); the
DataModules expose the ``Normalizer`` for inversion to physical units. Adapters own
the representation step (broadcast conditioning into channels, embed it, build graph
features, ...) — the views never pre-bake one.

Keys, steady-state view (`ml.data.steady`):

- ``inputs``  — ``(C_static, nx, ny)``: the static channels, in the file's
  ``static_input_fields`` order. Under ``input_source: initial_state`` the file
  carries no statics and this is instead the single seeded channel — the
  trajectory's t = 0 state frame, normalized with and named after the state field.
- ``target``  — ``(T, nx, ny)``: temperature at the target snapshots (default: the
  final annual cycle). Absent for the inputs-only test split.
- ``injection_flow`` / ``injection_temperature`` — ``(T,)``: the shared operating
  cycle at the target snapshots. Present **iff** the file carries the series —
  datasets without forcing series (PDEBench) omit the keys.
- ``snapshot_days`` — ``(T,)``: the target snapshots' simulation days (raw units —
  a coordinate, not a normalized field).
- ``trajectory`` — scalar int64: the trajectory index within the step file.

Keys, autoregressive view (`ml.data.windows`) — same conventions, plus:

- ``state_in`` — ``(T_in, nx, ny)``: the window's input temperature snapshots (the
  virtual background state for windows starting at day 0).
- ``target``   — ``(T_out, nx, ny)``: the window's prediction targets.
- conditioning keys cover the **whole window** (``T_in + T_out``,).
"""

from __future__ import annotations

import torch

type Batch = dict[str, torch.Tensor]

# Single state field, needed by name to normalize the virtual background of stateless files
STATE_FIELD = "temperature"

# Converter's fixed names for the shared injection series; stored field order is not contract
INJECTION_FLOW_FIELD = "injection_flow_norm"
INJECTION_TEMPERATURE_FIELD = "injection_temperature"

# Batch keys
KEY_INPUTS = "inputs"
KEY_TARGET = "target"
KEY_STATE_IN = "state_in"
KEY_INJECTION_FLOW = "injection_flow"
KEY_INJECTION_TEMPERATURE = "injection_temperature"
KEY_SNAPSHOT_DAYS = "snapshot_days"
KEY_TRAJECTORY = "trajectory"

# Stored series field -> batch key in emission order; each key is emitted iff the file has it
SERIES_KEYS: dict[str, str] = {
    INJECTION_FLOW_FIELD: KEY_INJECTION_FLOW,
    INJECTION_TEMPERATURE_FIELD: KEY_INJECTION_TEMPERATURE,
}
