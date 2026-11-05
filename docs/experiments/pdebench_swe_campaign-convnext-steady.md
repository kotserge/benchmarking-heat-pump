# pdebench_swe_campaign · convnext · steady

| Run | |
|---|---|
| Data | [doi:10.18419/darus-2986](https://doi.org/10.18419/darus-2986), version 8.0 |
| Local run | `ml/runs/pdebench_swe_campaign/convnext/steady/seed0/` |
| State | `finished` (status.yaml, updated 2026-08-20T21:03:16+00:00) |
| Epochs | 200 of 200 |
| Optimizer steps | 9000 |
| Parameters | 42,906,052 |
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
DEVICES=1 ACCUM=16 SEEDS=0 bash scripts/slurm/submit.sh pdebench_swe_campaign convnext steady
SEEDS=0 bash scripts/slurm/submit.sh --evaluate pdebench_swe_campaign convnext steady
just train step=pdebench_swe_campaign model=convnext paradigm=steady seed=0 trainer.accumulate_grad_batches=16
just eval step=pdebench_swe_campaign model=convnext paradigm=steady seed=0
```

## Results: local run

`analysis/results/metrics.csv`, checkpoint `last.ckpt`, evaluated 2026-08-24T11:17:10+00:00.

| Metric | Validation | Test |
|--------|---:|---:|
| nRMSE [-] | 0.002476 | 0.002542 |
| MSE (raw) [-] | 6.908e-06 | 7.269e-06 |
| MAE (raw) [-] | 0.001371 | 0.001424 |
| Max Error (raw) [-] | 0.0887 | 0.0887 |
| RMSE (raw) [-] | 0.002628 | 0.002696 |

## Results: published (`swe_metrics.yaml`)

[DARUS-6436](https://doi.org/10.18419/DARUS-6436) v1.0, `SWE/ConvNeXt/swe_metrics.yaml`; checkpoint `last.ckpt`; samples val 180, test 100; label range 0.2559 .. 2 °C; metrics: Stepwise-Benchmarking-HPs code/{metrics,eval}.py @ 921978d.

| Metric | Validation | Test |
|--------|---:|---:|
| MSE (normed) [-] | 2.271e-06 | 2.39e-06 |
| MSE (unnormed) [degC^2] | 6.908e-06 | 7.269e-06 |
| MAE (normed) [-] | 0.0007863 | 0.0008165 |
| MAE (unnormed) [degC] | 0.001371 | 0.001424 |
| Max Error (normed) [-] | 0.05086 | 0.05086 |
| Max Error (unnormed) [degC] | 0.0887 | 0.0887 |
| MAPE (normed) [%] | 0.002203 | 0.3496 |
| RMSE (normed) [-] | 0.001507 | 0.001546 |
| RMSE (unnormed) [degC] | 0.002628 | 0.002696 |

## Figures

- [bars_swe_test.png](../../analysis/figures/bars_swe_test.png) (local runs, all models of pdebench_swe_campaign)
- [heatmap_test.png](../../analysis/figures/heatmap_test.png) (local runs, all models, all steps)
