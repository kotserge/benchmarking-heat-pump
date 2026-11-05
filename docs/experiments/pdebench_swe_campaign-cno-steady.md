# pdebench_swe_campaign · cno · steady

| Run | |
|---|---|
| Data | [doi:10.18419/darus-2986](https://doi.org/10.18419/darus-2986), version 8.0 |
| Local run | `ml/runs/pdebench_swe_campaign/cno/steady/seed0/` |
| State | `finished` (status.yaml, updated 2026-08-21T07:58:50+00:00) |
| Epochs | 1000 of 1000 |
| Optimizer steps | 23000 |
| Parameters | 44,954,846 |
| Model size | 171.5 MB |

## Recipe

Resolved `config.yaml` of the local run.

| | |
|---|---|
| Optimizer | name adam, lr 0.001, weight_decay 1e-06 |
| Scheduler | name step, step_size 1, gamma 0.98 |
| Loss | l1 |
| Global batch | 32 |
| Devices x accumulation | 1 x 32 |
| Precision | 32-true, float32 matmul high |
| Normalization | minmax |
| Split | split_seed 0, val_fraction 0.2 |

## Commands

With the current scripts:

```bash
DEVICES=1 ACCUM=32 SEEDS=0 bash scripts/slurm/submit.sh pdebench_swe_campaign cno steady
SEEDS=0 bash scripts/slurm/submit.sh --evaluate pdebench_swe_campaign cno steady
just train step=pdebench_swe_campaign model=cno paradigm=steady seed=0 trainer.accumulate_grad_batches=32
just eval step=pdebench_swe_campaign model=cno paradigm=steady seed=0
```

## Results: local run

`analysis/results/metrics.csv`, checkpoint `last.ckpt`, evaluated 2026-08-24T11:17:33+00:00.

| Metric | Validation | Test |
|--------|---:|---:|
| nRMSE [-] | 0.04839 | 0.04894 |
| MSE (raw) [-] | 0.003294 | 0.003359 |
| MAE (raw) [-] | 0.02639 | 0.02702 |
| Max Error (raw) [-] | 1.127 | 1.141 |
| RMSE (raw) [-] | 0.05739 | 0.05796 |

## Results: published (`swe_metrics.yaml`)

[DARUS-6436](https://doi.org/10.18419/DARUS-6436) v1.0, `SWE/CNO/swe_metrics.yaml`; checkpoint `last.ckpt`; samples val 180, test 100; label range 0.2559 .. 2 °C; metrics: Stepwise-Benchmarking-HPs code/{metrics,eval}.py @ 921978d.

| Metric | Validation | Test |
|--------|---:|---:|
| MSE (normed) [-] | 0.001083 | 0.001104 |
| MSE (unnormed) [degC^2] | 0.003294 | 0.003359 |
| MAE (normed) [-] | 0.01513 | 0.01549 |
| MAE (unnormed) [degC] | 0.02639 | 0.02702 |
| Max Error (normed) [-] | 0.6463 | 0.6541 |
| Max Error (unnormed) [degC] | 1.127 | 1.141 |
| MAPE (normed) [%] | 0.06412 | 1.59e+09 |
| RMSE (normed) [-] | 0.03291 | 0.03323 |
| RMSE (unnormed) [degC] | 0.05739 | 0.05796 |

## Figures

- [bars_swe_test.png](../../analysis/figures/bars_swe_test.png) (local runs, all models of pdebench_swe_campaign)
- [heatmap_test.png](../../analysis/figures/heatmap_test.png) (local runs, all models, all steps)
