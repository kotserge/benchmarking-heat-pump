# Overview

Training and evaluation code for the general-architecture baselines of the paper *Stepwise
Benchmarking on Real-World, Data-Scarce Groundwater Problems*.

## Benchmark

A model predicts the 2D subsurface temperature field around interacting open-loop groundwater
heat pumps, in three steps of increasing complexity and decreasing data:

| Step | Problem | Grid |
|------|---------|------|
| `step1` | one pump | 320 x 1280 |
| `step2` | two interacting pumps | 1280 x 1280 |
| `step3` | up to thousands of pumps | 2560 x 2560 |

PDEBench problems check that every model is set up correctly: 2D shallow water
(`pdebench_swe`, and `pdebench_swe_campaign` in the heat-pump task shape) and 2D Darcy flow
(`pdebench_darcy`). Datasets, fields and splits: [data/](data/).

## Task views

- **Steady** (`paradigm=steady`): the static input fields map to the four seasonal temperature
  fields of the final year in one forward pass. This is the setting the paper reports.
- **Autoregressive** (`paradigm=ar`): the model advances the temperature field one window at a
  time. Training is teacher-forced; evaluation rolls out from the uniform 10 °C initial state.

## Architectures

Each architecture is trained under its own paper's recipe (`ml/conf/model/<name>.yaml`) at a
common budget of about 44 M parameters.

| Architecture | Type | Parameters | Paradigms |
|--------------|------|-----------:|-----------|
| TFNO | tensorized Fourier neural operator | 44.8 M | steady, AR |
| ConvNeXt UNet | CNN U-Net (The Well) | 42.9 M | steady, AR |
| CNO | alias-free convolutional operator | 45.0 M | steady, AR |
| scOT | hierarchical SwinV2 operator transformer | 39.9 M | steady, AR |
| DPOT | AFNO-mixing transformer | 43.4 M | steady, AR |
| FFNO | factorized Fourier neural operator | 43.7 M | steady, AR |
| AViT | axial spatiotemporal ViT (MPP) | 45.2 M | AR |

`debug_cnn` is a tiny model for smoke tests, outside the budget.

## Metrics

On the heat-pump steps: MAE, RMSE, MSE and maximum error, each reported on the dataset's
official label range ("(normed)") and in physical °C ("(unnormed)"); MAPE; PAT at 0.1 °C and
1.0 °C; the plume shape mismatch (f_shape) and the masked MAE (f_focus). Key strings and
formulas match the reference evaluation, so result files compare directly. The PDEBench
problems drop the four plume metrics, which need a background temperature, and add nRMSE. Every
run also reports its parameter count and model size.

## Scope

- The paper reports TFNO, ConvNeXt UNet, CNO, scOT and DPOT in the steady setting. FFNO and AViT
  are implemented but not part of the reported results.
- The problem-specific U-Net and LGCNN baselines are not part of this repository.

## Further reading

- [setup.md](setup.md): installation and checks
- [runbook.md](runbook.md): bare GPU nodes and Slurm clusters
- [conventions.md](conventions.md): artifacts, run identity, seeds
- [data/](data/): sources, schema, splits
