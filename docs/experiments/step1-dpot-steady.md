# step1 · dpot · steady

| Run | |
|---|---|
| Data | [doi:10.18419/DARUS-5806](https://doi.org/10.18419/DARUS-5806), version 3 |
| Local run | `ml/runs/step1/dpot/steady/seed0/` |
| State | `finished` (status.yaml, updated 2026-08-21T06:39:48+00:00) |
| Epochs | 500 of 500 |
| Optimizer steps | 2500 |
| Parameters | 43,439,016 |
| Model size | 165.7 MB |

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
DEVICES=1 ACCUM=160 SEEDS=0 bash scripts/slurm/submit.sh step1 dpot steady
SEEDS=0 bash scripts/slurm/submit.sh --evaluate step1 dpot steady
just train step=step1 model=dpot paradigm=steady seed=0 trainer.accumulate_grad_batches=160
just eval step=step1 model=dpot paradigm=steady seed=0
```

## Results: local run

`analysis/results/metrics.csv`, checkpoint `last.ckpt`, evaluated 2026-08-24T11:48:33+00:00.

| Metric | Validation | Test |
|--------|---:|---:|
| MSE (normed) [-] | 9.301e-05 | 0.0001058 |
| MAE (normed) [-] | 0.001344 | 0.001444 |
| MAPE (normed) [%] | 0.002951 | 0.003256 |
| RMSE (normed) [-] | 0.009644 | 0.01028 |
| Max Error (normed) [-] | 0.4971 | 0.4988 |
| PAT 0.1 degC [%] | 2.165 | 2.411 |
| MaskedMAE (normed) [-] | 1 | 1 |
| Shape mismatch (normed) [-] | 1 | 1.001 |
| MaskedMAE (normed) [-] (pooled) | 1.001 | 1 |
| Shape mismatch (normed) [-] (pooled) | 1 | 1 |
| n_excluded MaskedMAE (normed) [-] | 10 | 3 |

## Results: published (`step1_metrics.yaml`)

[DARUS-6436](https://doi.org/10.18419/DARUS-6436) v1.0, `Step_1/DPOT/step1_metrics.yaml`; checkpoint `last.ckpt`; samples val 177, test 98; label range 5.655 .. 14.99 °C; metrics: Stepwise-Benchmarking-HPs code/{metrics,eval}.py @ 921978d.

| Metric | Validation | Test |
|--------|---:|---:|
| MSE (normed) [-] | 0.0001068 | 0.0001215 |
| MSE (unnormed) [degC^2] | 0.009301 | 0.01058 |
| MAE (normed) [-] | 0.001441 | 0.001548 |
| MAE (unnormed) [degC] | 0.01344 | 0.01444 |
| Max Error (normed) [-] | 0.5328 | 0.5346 |
| Max Error (unnormed) [degC] | 4.971 | 4.988 |
| MAPE (normed) [%] | 0.003762 | 0.004593 |
| PAT 0.1degC (unnormed) [%] | 2.165 | 2.411 |
| PAT 1.0degC (unnormed) [%] | 0.1732 | 0.1955 |
| MaskedMAE (normed) [-] | 1 | 1 |
| Shape mismatch (unnormed) [-] | 1 | 1.001 |
| RMSE (normed) [-] | 0.01034 | 0.01102 |
| RMSE (unnormed) [degC] | 0.09644 | 0.1028 |

## Figures

- [bars_step1_test.png](../../analysis/figures/bars_step1_test.png) (local runs, all models of step1)
- [heatmap_test.png](../../analysis/figures/heatmap_test.png) (local runs, all models, all steps)
