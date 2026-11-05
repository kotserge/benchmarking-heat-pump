# pdebench_swe_campaign · tfno · steady

| Run | |
|---|---|
| Data | [doi:10.18419/darus-2986](https://doi.org/10.18419/darus-2986), version 8.0 |
| Local run | `ml/runs/pdebench_swe_campaign/tfno/steady/seed0/` |
| State | `finished` (status.yaml, updated 2026-08-20T21:02:41+00:00) |
| Epochs | 500 of 500 |
| Optimizer steps | 22500 |
| Parameters | 44,758,948 |
| Model size | 340.0 MB |

## Recipe

Resolved `config.yaml` of the local run.

| | |
|---|---|
| Optimizer | name adam, lr 0.001, weight_decay 0.0001 |
| Scheduler | name step, step_size 100, gamma 0.5 |
| Loss | h1 |
| Global batch | 16 |
| Devices x accumulation | 1 x 16 |
| Precision | 32-true, float32 matmul high |
| Normalization | minmax |
| Split | split_seed 0, val_fraction 0.2 |

## Commands

With the current scripts:

```bash
DEVICES=1 ACCUM=16 SEEDS=0 bash scripts/slurm/submit.sh pdebench_swe_campaign tfno steady
SEEDS=0 bash scripts/slurm/submit.sh --evaluate pdebench_swe_campaign tfno steady
just train step=pdebench_swe_campaign model=tfno paradigm=steady seed=0 trainer.accumulate_grad_batches=16
just eval step=pdebench_swe_campaign model=tfno paradigm=steady seed=0
```

## Results: local run

`analysis/results/metrics.csv`, checkpoint `last.ckpt`, evaluated 2026-08-24T11:16:46+00:00.

| Metric | Validation | Test |
|--------|---:|---:|
| nRMSE [-] | 0.0004472 | 0.0004487 |
| MSE (raw) [-] | 2.387e-07 | 2.412e-07 |
| MAE (raw) [-] | 0.0003279 | 0.0003312 |
| Max Error (raw) [-] | 0.009488 | 0.007164 |
| RMSE (raw) [-] | 0.0004886 | 0.0004912 |

## Results: published (`swe_metrics.yaml`)

[DARUS-6436](https://doi.org/10.18419/DARUS-6436) v1.0, `SWE/TFNO/swe_metrics.yaml`; checkpoint `last.ckpt`; samples val 180, test 100; label range 0.2559 .. 2 °C; metrics: Stepwise-Benchmarking-HPs code/{metrics,eval}.py @ 921978d.

| Metric | Validation | Test |
|--------|---:|---:|
| MSE (normed) [-] | 7.847e-08 | 7.93e-08 |
| MSE (unnormed) [degC^2] | 2.387e-07 | 2.412e-07 |
| MAE (normed) [-] | 0.000188 | 0.0001899 |
| MAE (unnormed) [degC] | 0.0003279 | 0.0003312 |
| Max Error (normed) [-] | 0.00544 | 0.004108 |
| Max Error (unnormed) [degC] | 0.009488 | 0.007164 |
| MAPE (normed) [%] | 0.0004944 | 5.737e+06 |
| RMSE (normed) [-] | 0.0002801 | 0.0002816 |
| RMSE (unnormed) [degC] | 0.0004886 | 0.0004912 |

## Figures

- [bars_swe_test.png](../../analysis/figures/bars_swe_test.png) (local runs, all models of pdebench_swe_campaign)
- [heatmap_test.png](../../analysis/figures/heatmap_test.png) (local runs, all models, all steps)
