# Data sources

Every dataset is downloaded from DaRUS (https://darus.uni-stuttgart.de) by `data-fetch`, verified
against the committed manifest in `data/manifests/<step>.yaml` (DOI, version, per-file checksum).
Licences and citations: `THIRD_PARTY_LICENSES.md`, Datasets.

| Step | Problem | Grid | DOI | Pinned version |
|------|---------|------|-----|----------------|
| `step1` | single heat plume | 320 x 1280 | [10.18419/DARUS-5806](https://doi.org/10.18419/DARUS-5806) | 3 (labels 4.0) |
| `step2` | two interacting plumes | 1280 x 1280 | [10.18419/DARUS-5807](https://doi.org/10.18419/DARUS-5807) | 3 (labels 4.0) |
| `step3` | scaled-up domain | 2560 x 2560 | [10.18419/DARUS-5808](https://doi.org/10.18419/DARUS-5808) | 2 |
| `pdebench_darcy` | PDEBench 2D Darcy flow, beta = 1.0 | | [10.18419/darus-2986](https://doi.org/10.18419/darus-2986) | 8.0 |
| `pdebench_swe` | PDEBench 2D shallow water, radial dam break | | [10.18419/darus-2986](https://doi.org/10.18419/darus-2986) | 8.0 |

- The heat-pump test labels are access-restricted: download `test_labels_hidden.zip` with an
  authorized account and ingest it with `data-labels` (`data/manifests/<step>_labels.yaml` pins
  it).
- `pdebench_swe_campaign` is not a download: it trains on the `pdebench_swe` files in the
  heat-pump task shape.
- `data-manifest step=<step>` re-pins a manifest after a version bump; results are only
  comparable across one pinned version.
- The pretrained models, predictions and metrics of the paper are published as
  [10.18419/DARUS-6436](https://doi.org/10.18419/DARUS-6436) (CC BY 4.0); their metrics are in
  [../experiments/](../experiments/).
- `data/tests/examples/Sim_1.npz` and `data/tests/fixtures/step1_general/` are taken from Step 1.
