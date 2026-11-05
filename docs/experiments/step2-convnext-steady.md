# step2 · convnext · steady

| Run | |
|---|---|
| Data | [doi:10.18419/DARUS-5807](https://doi.org/10.18419/DARUS-5807), version 3 |
| Local run | `ml/runs/step2/convnext/steady/seed0/` |
| State | `finished` (status.yaml, updated 2026-08-21T04:51:22+00:00) |
| Epochs | 200 of 200 |
| Optimizer steps | 3400 |
| Parameters | 42,908,932 |
| Model size | 163.7 MB |

## Recipe

Resolved `config.yaml` of the local run.

| | |
|---|---|
| Optimizer | name adamw, lr 0.0005, weight_decay 0.01 |
| Scheduler | name warmup_cosine, warmup_epochs 5, max_epochs ${..epochs} |
| Loss | mse |
| Global batch | 16 |
| Devices x accumulation | 1 x 16 |
| Precision | 32-true, float32 matmul high |
| Normalization | minmax |
| Split | split_seed 0, val_fraction 0.2 |

## Commands

With the current scripts:

```bash
DEVICES=1 ACCUM=16 SEEDS=0 bash scripts/slurm/submit.sh step2 convnext steady
SEEDS=0 bash scripts/slurm/submit.sh --evaluate step2 convnext steady
just train step=step2 model=convnext paradigm=steady seed=0 trainer.accumulate_grad_batches=16
just eval step=step2 model=convnext paradigm=steady seed=0
```

## Results: local run

`analysis/results/metrics.csv`, checkpoint `last.ckpt`, evaluated 2026-08-24T11:53:11+00:00.

| Metric | Validation | Test |
|--------|---:|---:|
| MSE (normed) [-] | 4.949e-05 | 1.427e-05 |
| MAE (normed) [-] | 0.0006612 | 0.0004182 |
| MAPE (normed) [%] | 0.001455 | 0.0008645 |
| RMSE (normed) [-] | 0.007035 | 0.003778 |
| Max Error (normed) [-] | 0.4732 | 0.539 |
| PAT 0.1 degC [%] | 0.9542 | 0.7382 |
| MaskedMAE (normed) [-] | 0.8408 | 0.7801 |
| Shape mismatch (normed) [-] | 0.9285 | 0.908 |
| MaskedMAE (normed) [-] (pooled) | 0.8982 | 0.906 |
| Shape mismatch (normed) [-] (pooled) | 0.9626 | 0.948 |
| n_excluded MaskedMAE (normed) [-] | 3 | 3 |

## Results: published (`step2_metrics.yaml`)

[DARUS-6436](https://doi.org/10.18419/DARUS-6436) v1.0, `Step_2/ConvNeXt/step2_metrics.yaml`; checkpoint `last.ckpt`; samples val 67, test 43; label range 5.668 .. 14.98 °C; metrics: Stepwise-Benchmarking-HPs code/{metrics,eval}.py @ 921978d.

| Metric | Validation | Test |
|--------|---:|---:|
| MSE (normed) [-] | 5.702e-05 | 1.644e-05 |
| MSE (unnormed) [degC^2] | 0.004949 | 0.001427 |
| MAE (normed) [-] | 0.0007097 | 0.0004489 |
| MAE (unnormed) [degC] | 0.006612 | 0.004182 |
| Max Error (normed) [-] | 0.5079 | 0.5785 |
| Max Error (unnormed) [degC] | 4.732 | 5.39 |
| MAPE (normed) [%] | 0.001838 | 0.001014 |
| PAT 0.1degC (unnormed) [%] | 0.9542 | 0.7382 |
| PAT 1.0degC (unnormed) [%] | 0.113 | 0.0236 |
| MaskedMAE (normed) [-] | 0.8408 | 0.7801 |
| Shape mismatch (unnormed) [-] | 0.9285 | 0.908 |
| RMSE (normed) [-] | 0.007551 | 0.004055 |
| RMSE (unnormed) [degC] | 0.07035 | 0.03778 |

## Figures

- [bars_step2_test.png](../../analysis/figures/bars_step2_test.png) (local runs, all models of step2)
- [heatmap_test.png](../../analysis/figures/heatmap_test.png) (local runs, all models, all steps)
