# step1 · convnext · steady

| Run | |
|---|---|
| Data | [doi:10.18419/DARUS-5806](https://doi.org/10.18419/DARUS-5806), version 3 |
| Local run | `ml/runs/step1/convnext/steady/seed0/` |
| State | `finished` (status.yaml, updated 2026-08-21T01:06:04+00:00) |
| Epochs | 200 of 200 |
| Optimizer steps | 9000 |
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
DEVICES=1 ACCUM=16 SEEDS=0 bash scripts/slurm/submit.sh step1 convnext steady
SEEDS=0 bash scripts/slurm/submit.sh --evaluate step1 convnext steady
just train step=step1 model=convnext paradigm=steady seed=0 trainer.accumulate_grad_batches=16
just eval step=step1 model=convnext paradigm=steady seed=0
```

## Results: local run

`analysis/results/metrics.csv`, checkpoint `last.ckpt`, evaluated 2026-08-24T11:20:59+00:00.

| Metric | Validation | Test |
|--------|---:|---:|
| MSE (normed) [-] | 3.646e-05 | 4.205e-05 |
| MAE (normed) [-] | 0.00106 | 0.001105 |
| MAPE (normed) [%] | 0.0022 | 0.00235 |
| RMSE (normed) [-] | 0.006038 | 0.006485 |
| Max Error (normed) [-] | 0.3988 | 0.3531 |
| PAT 0.1 degC [%] | 1.76 | 1.945 |
| MaskedMAE (normed) [-] | 0.7637 | 0.72 |
| Shape mismatch (normed) [-] | 0.6797 | 0.5711 |
| MaskedMAE (normed) [-] (pooled) | 0.5727 | 0.5809 |
| Shape mismatch (normed) [-] (pooled) | 0.701 | 0.7086 |
| n_excluded MaskedMAE (normed) [-] | 10 | 3 |

## Results: published (`step1_metrics.yaml`)

[DARUS-6436](https://doi.org/10.18419/DARUS-6436) v1.0, `Step_1/ConvNeXt/step1_metrics.yaml`; checkpoint `last.ckpt`; samples val 177, test 98; label range 5.655 .. 14.99 °C; metrics: Stepwise-Benchmarking-HPs code/{metrics,eval}.py @ 921978d.

| Metric | Validation | Test |
|--------|---:|---:|
| MSE (normed) [-] | 4.187e-05 | 4.83e-05 |
| MSE (unnormed) [degC^2] | 0.003646 | 0.004205 |
| MAE (normed) [-] | 0.001136 | 0.001184 |
| MAE (unnormed) [degC] | 0.0106 | 0.01105 |
| Max Error (normed) [-] | 0.4274 | 0.3784 |
| Max Error (unnormed) [degC] | 3.988 | 3.531 |
| MAPE (normed) [%] | 0.002594 | 0.002876 |
| PAT 0.1degC (unnormed) [%] | 1.76 | 1.945 |
| PAT 1.0degC (unnormed) [%] | 0.07118 | 0.08258 |
| MaskedMAE (normed) [-] | 0.7637 | 0.72 |
| Shape mismatch (unnormed) [-] | 0.6797 | 0.5712 |
| RMSE (normed) [-] | 0.006471 | 0.00695 |
| RMSE (unnormed) [degC] | 0.06038 | 0.06485 |

## Figures

- [bars_step1_test.png](../../analysis/figures/bars_step1_test.png) (local runs, all models of step1)
- [heatmap_test.png](../../analysis/figures/heatmap_test.png) (local runs, all models, all steps)
