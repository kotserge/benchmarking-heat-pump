# dataprep

Downloads the benchmark datasets from DaRUS and converts them into `sciml-data-schema` HDF5
files that `ml/` trains on. Downloads are verified against committed manifests (DOI, version,
per-file checksums), and conversion streams one datapoint at a time. Two dataset families:
`heat-pumps` (Steps 1 to 3) and `pdebench` (the shallow-water and Darcy problems;
`docs/data/sources.md`).

## Installation

Needs `sciml-data-schema` checked out next to the repository (`docs/setup.md`).

```bash
uv sync             # or `just sync` from the repository root
uv run pytest -q    # offline
```

## Usage

```bash
uv run data-fetch   step=step1                    # -> datasets/heat-pumps/raw/step1/
uv run data-convert step=step1                    # -> datasets/heat-pumps/step1_{train,test}.h5
uv run data-labels  step=step1 labels.archive=<test_labels_hidden.zip>   # restricted test labels
```

Every flag, the labeled test split and small subsets: `docs/runbook.md`. Fields, units and
splits: `docs/data/`.

## Structure

```
data/
  conf/
    config.yaml            # option groups: fetch, labels, convert
    step/<step>.yaml       # per-step DOI, version, dataset family
  manifests/               # committed download pins per step
  src/dataprep/
    channels.py            # channel names and order
    general.py             # metadata file parsers
    manifest.py, darus.py  # DaRUS listing and manifest verification
    fetch.py, subset.py, httprange.py   # download layer
    labels.py              # restricted test labels ingestion
    convert.py             # streaming npz -> HDF5 conversion and statistics
    pdebench.py            # PDEBench problem registry and source layouts
    paths.py               # repository-anchored paths
    cli/                   # the four entry points
  tests/
```

Raw downloads land in `../datasets/<family>/raw/<step>/`, converted files in
`../datasets/<family>/`; both are gitignored.
