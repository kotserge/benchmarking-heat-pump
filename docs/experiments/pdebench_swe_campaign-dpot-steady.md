# pdebench_swe_campaign · dpot · steady

| Run | |
|---|---|
| Data | [doi:10.18419/darus-2986](https://doi.org/10.18419/darus-2986), version 8.0 |
| Local run | `ml/runs/pdebench_swe_campaign/dpot/steady/seed0/` |
| State | `finished` (status.yaml, updated 2026-08-21T00:21:43+00:00) |
| Epochs | 500 of 500 |
| Optimizer steps | 2500 |
| Parameters | 44,165,096 |
| Model size | 168.5 MB |

## Recipe

Resolved `config.yaml` of the local run.

| | |
|---|---|
| Optimizer | name adamw, lr 0.001, weight_decay 1e-06, betas [0.9, 0.9] |
| Scheduler | name onecycle, max_lr 0.001, total_steps ${..epochs}, pct_start 0.2, div_factor 10000.0, final_div_factor 10000.0 |
| Loss | l2rel |
| Global batch | 160 |
| Devices x accumulation | 1 x 160 |
| Precision | 32-true, float32 matmul high |
| Normalization | minmax |
| Split | split_seed 0, val_fraction 0.2 |

## Commands

With the current scripts:

```bash
DEVICES=1 ACCUM=160 SEEDS=0 bash scripts/slurm/submit.sh pdebench_swe_campaign dpot steady
SEEDS=0 bash scripts/slurm/submit.sh --evaluate pdebench_swe_campaign dpot steady
just train step=pdebench_swe_campaign model=dpot paradigm=steady seed=0 trainer.accumulate_grad_batches=160
just eval step=pdebench_swe_campaign model=dpot paradigm=steady seed=0
```

## Results: local run

`analysis/results/metrics.csv`, checkpoint `last.ckpt`, evaluated 2026-08-24T11:18:20+00:00.

| Metric | Validation | Test |
|--------|---:|---:|
| nRMSE [-] | 0.001567 | 0.001655 |
| MSE (raw) [-] | 2.919e-06 | 3.224e-06 |
| MAE (raw) [-] | 0.001016 | 0.001068 |
| Max Error (raw) [-] | 0.04692 | 0.04508 |
| RMSE (raw) [-] | 0.001709 | 0.001796 |

## Results: published (`swe_metrics.yaml`)

[DARUS-6436](https://doi.org/10.18419/DARUS-6436) v1.0, `SWE/DPOT/swe_metrics.yaml`; checkpoint `last.ckpt`; samples val 180, test 100; label range 0.2559 .. 2 °C; metrics: Stepwise-Benchmarking-HPs code/{metrics,eval}.py @ 921978d.

| Metric | Validation | Test |
|--------|---:|---:|
| MSE (normed) [-] | 9.596e-07 | 1.06e-06 |
| MSE (unnormed) [degC^2] | 2.919e-06 | 3.224e-06 |
| MAE (normed) [-] | 0.0005824 | 0.0006126 |
| MAE (unnormed) [degC] | 0.001016 | 0.001068 |
| Max Error (normed) [-] | 0.02681 | 0.02582 |
| Max Error (unnormed) [degC] | 0.04677 | 0.04503 |
| MAPE (normed) [%] | 0.00141 | 1.477e+07 |
| RMSE (normed) [-] | 0.0009796 | 0.001029 |
| RMSE (unnormed) [degC] | 0.001708 | 0.001796 |

## Figures

- [bars_swe_test.png](../../analysis/figures/bars_swe_test.png) (local runs, all models of pdebench_swe_campaign)
- [heatmap_test.png](../../analysis/figures/heatmap_test.png) (local runs, all models, all steps)
