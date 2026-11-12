# Data schema

Converted files are HDF5 in the [`sciml-data-schema`](https://github.com/kotserge/sciml-data-schema) format, pinned to `v0.3.0`.
Channel indices and names live only in `dataprep.channels`.

## Heat pumps (`step1` to `step3`)

| Field | npz index | Role | Unit | Extent |
|-------|-----------|------|------|--------|
| `conductivity` | input 0 | coefficient | m/d | static |
| `hydraulic_head` | input 1 | coefficient | m a.s.l. | static |
| `aquifer_thickness` | input 2 | coefficient | m | static |
| `darcy_velocity_x` | input 3 | coefficient | m/d | static |
| `darcy_velocity_y` | input 4 | coefficient | m/d | static |
| `well_flow_rates` | input 5 | forcing | m³/d | static |
| `temperature` | label 0 | state | °C | time-varying |

- The shared injection series (`general/`, ten years at 5-day resolution) are sampled at the
  snapshot days into the forcing fields `injection_flow_norm` and `injection_temperature`.
- `convert.snapshots=all` keeps all 40 seasonal temperature snapshots; `last4` only the evaluated
  final year. Separate label files ship only that final year.
- `darcy_velocity_x`/`darcy_velocity_y` store -K·∇h with an index-space gradient, so their "m/d"
  values are scaled by the cell size (recorded in each file's provenance).
- Normalization is min-max on the publishers' official ranges (`normalization_info.yaml`); metrics
  are computed on fields decoded back to physical units (°C).

## PDEBench (`pdebench_darcy`, `pdebench_swe`)

| Step | Layout | Fields | Paradigm |
|------|--------|--------|----------|
| `pdebench_darcy` | flat tensors | `diffusion_coefficient` (coefficient) → `solution` (state, dimensionless) | steady |
| `pdebench_swe` | one group per sample | `water_depth` (state, m) over the stored time axis | autoregressive |

Read directly from the published HDF5 layouts; no PDEBench code is used.
