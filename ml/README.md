# ml

PyTorch Lightning training and evaluation of the benchmark models. The harness
is shared: data loading, the two task views, the metrics, the run layout and
the parameter-budget check. Each model brings an adapter (an `nn.Module` that
consumes the common batch dictionary) and a config with its architecture size
and the training recipe from its paper (`conf/model/<name>.yaml`); vendored
upstream code sits in the adapter's `vendor/` directory.

The task views (`steady`, `ar`), the architectures and the metrics: `docs/overview.md`.

## Installation

Needs `sciml-data-schema` checked out next to the repository (`docs/setup.md`). Pick exactly one
torch extra:

```bash
uv sync --extra cpu                  # dev machines
uv sync --extra cu128                # GPU nodes (CUDA 12.8)
uv run pytest -q                     # offline
```

## Usage

```bash
uv run ml-train step=step1 model=convnext paradigm=steady seed=0    # -> runs/step1/convnext/steady/seed0/
uv run ml-eval  step=step1 model=convnext paradigm=steady seed=0    # -> eval/<step>_metrics.yaml + predictions
uv run ml-baselines step=step1 paradigm=steady                      # persistence / constant reference scores
```

Every flag: `docs/runbook.md`. Run layout: `docs/conventions.md`. Adding a model:
`docs/conventions.md` § *Adding a model*.

## Structure

```
ml/
  conf/
    config.yaml, eval.yaml, baselines.yaml   # ml-train / ml-eval / ml-baselines
    step/, model/, paradigm/, logger/        # composition groups
    model_step/, paradigm_step/              # optional per-step specializations
  src/ml/
    data/          # HDF5 reader, normalization, split, batch dictionary, steady and AR views
    metrics.py     # benchmark and PDEBench metric sets
    models/        # MODELS registry, one adapter directory per architecture
    training/      # Lightning modules, optimizer/scheduler/loss registries, ml-train
    evaluation/    # ml-eval, ml-baselines
    paths.py       # repository-anchored paths
  tests/
```

### Vendored code

Our own code is MIT-licensed; the model code below keeps its upstream license
(full texts in `THIRD_PARTY_LICENSES.md`).

| Model | Upstream | License | Vendored |
|-------|----------|---------|----------|
| TFNO | [neuraloperator](https://github.com/neuraloperator/neuraloperator) 2.0.0 (`b307030d`) | MIT | FNO/TFNO model and layers; `LpLoss`/`H1Loss` in `ml.training.losses` |
| ConvNeXt UNet | [the_well](https://github.com/PolymathicAI/the_well) v1.2.0 (`bf4e08a3`) | BSD-3 | `UNetConvNext`; timm `DropPath` (Apache-2.0); warmup-cosine scheduler (PDE Arena, MIT) |
| FFNO | [fourierflow](https://github.com/alasdairtran/fourierflow) (`82d1689e`) | MIT | factorized FNO block, feed-forward, weight-normed linear |
| CNO | [ConvolutionalNeuralOperator](https://github.com/camlab-ethz/ConvolutionalNeuralOperator) (`6e765198`) | MIT | vanilla `CNO2d` (no CUDA kernel) |
| scOT | [poseidon](https://github.com/camlab-ethz/poseidon) (`b8fa28f5`) | no LICENSE file upstream | `model.py`; trained from scratch, no Poseidon weights |
| AViT | [multiple_physics_pretraining](https://github.com/PolymathicAI/multiple_physics_pretraining) (`e751fc25`) | MIT | models subtree |
| DPOT | [DPOT](https://github.com/thu-ml/DPOT) (`dcd2f9a9`) | no LICENSE file upstream; `AFNO2D` header: CC-BY-NC-SA-4.0 (NVIDIA) | `dpot.py` only |
