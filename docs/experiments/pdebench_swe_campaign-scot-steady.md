# pdebench_swe_campaign · scot · steady

| Run | |
|---|---|
| Data | [doi:10.18419/darus-2986](https://doi.org/10.18419/darus-2986), version 8.0 |
| Local run | `ml/runs/pdebench_swe_campaign/scot/steady/seed0/` |
| State | `finished` (status.yaml, updated 2026-08-21T12:18:12+00:00) |
| Epochs | 400 of 400 |
| Optimizer steps | 7200 |
| Parameters | 39,849,236 |
| Model size | 152.0 MB |

## Recipe

Resolved `config.yaml` of the local run.

| | |
|---|---|
| Optimizer | name adamw, lr 0.0005, weight_decay 1e-06 |
| Scheduler | name warmup_cosine, warmup_epochs 20, max_epochs ${..epochs} |
| Loss | l1rel |
| Global batch | 40 |
| Devices x accumulation | 1 x 40 |
| Precision | 32-true, float32 matmul high |
| Normalization | minmax |
| Split | split_seed 0, val_fraction 0.2 |

## Commands

With the current scripts:

```bash
DEVICES=1 ACCUM=40 SEEDS=0 bash scripts/slurm/submit.sh pdebench_swe_campaign scot steady
SEEDS=0 bash scripts/slurm/submit.sh --evaluate pdebench_swe_campaign scot steady
just train step=pdebench_swe_campaign model=scot paradigm=steady seed=0 trainer.accumulate_grad_batches=40
just eval step=pdebench_swe_campaign model=scot paradigm=steady seed=0
```

## Results: local run

`analysis/results/metrics.csv`, checkpoint `last.ckpt`, evaluated 2026-08-24T11:17:58+00:00.

| Metric | Validation | Test |
|--------|---:|---:|
| nRMSE [-] | 0.002841 | 0.002878 |
| MSE (raw) [-] | 9.207e-06 | 9.432e-06 |
| MAE (raw) [-] | 0.001041 | 0.001062 |
| Max Error (raw) [-] | 0.1527 | 0.1518 |
| RMSE (raw) [-] | 0.003034 | 0.003071 |

## Results: published (`swe_metrics.yaml`)

[DARUS-6436](https://doi.org/10.18419/DARUS-6436) v1.0, `SWE/scOT/swe_metrics.yaml`; checkpoint `last.ckpt`; samples val 180, test 100; label range 0.2559 .. 2 °C; metrics: Stepwise-Benchmarking-HPs code/{metrics,eval}.py @ 921978d.

| Metric | Validation | Test |
|--------|---:|---:|
| MSE (normed) [-] | 3.027e-06 | 3.101e-06 |
| MSE (unnormed) [degC^2] | 9.207e-06 | 9.432e-06 |
| MAE (normed) [-] | 0.0005967 | 0.000609 |
| MAE (unnormed) [degC] | 0.001041 | 0.001062 |
| Max Error (normed) [-] | 0.08753 | 0.08701 |
| Max Error (unnormed) [degC] | 0.1527 | 0.1518 |
| MAPE (normed) [%] | 0.002013 | 0.908 |
| RMSE (normed) [-] | 0.00174 | 0.001761 |
| RMSE (unnormed) [degC] | 0.003034 | 0.003071 |

## Figures

- [bars_swe_test.png](../../analysis/figures/bars_swe_test.png) (local runs, all models of pdebench_swe_campaign)
- [heatmap_test.png](../../analysis/figures/heatmap_test.png) (local runs, all models, all steps)
