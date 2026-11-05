# step1 · tfno · steady

| Run | |
|---|---|
| Data | [doi:10.18419/DARUS-5806](https://doi.org/10.18419/DARUS-5806), version 3 |
| Local run | `ml/runs/step1/tfno/steady/seed0/` |
| State | `finished` (status.yaml, updated 2026-08-21T15:41:00+00:00) |
| Epochs | 500 of 500 |
| Optimizer steps | 22500 |
| Parameters | 44,760,708 |
| Model size | 340.1 MB |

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
DEVICES=1 ACCUM=16 SEEDS=0 bash scripts/slurm/submit.sh step1 tfno steady
SEEDS=0 bash scripts/slurm/submit.sh --evaluate step1 tfno steady
just train step=step1 model=tfno paradigm=steady seed=0 trainer.accumulate_grad_batches=16
just eval step=step1 model=tfno paradigm=steady seed=0
```

## Results: local run

`analysis/results/metrics.csv`, checkpoint `last.ckpt`, evaluated 2026-08-24T11:41:03+00:00.

| Metric | Validation | Test |
|--------|---:|---:|
| MSE (normed) [-] | 0.003281 | 0.002961 |
| MAE (normed) [-] | 0.0374 | 0.0398 |
| MAPE (normed) [%] | 0.075 | 0.08003 |
| RMSE (normed) [-] | 0.05728 | 0.05441 |
| Max Error (normed) [-] | 0.65 | 0.6048 |
| PAT 0.1 degC [%] | 70.04 | 79.65 |
| MaskedMAE (normed) [-] | 2706 | 481.5 |
| Shape mismatch (normed) [-] | 101.6 | 122 |
| MaskedMAE (normed) [-] (pooled) | 27.45 | 13.7 |
| Shape mismatch (normed) [-] (pooled) | 21.11 | 21.7 |
| n_excluded MaskedMAE (normed) [-] | 10 | 3 |

## Results: published (`step1_metrics.yaml`)

[DARUS-6436](https://doi.org/10.18419/DARUS-6436) v1.0, `Step_1/TFNO/step1_metrics.yaml`; checkpoint `last.ckpt`; samples val 177, test 98; label range 5.655 .. 14.99 °C; metrics: Stepwise-Benchmarking-HPs code/{metrics,eval}.py @ 921978d.

| Metric | Validation | Test |
|--------|---:|---:|
| MSE (normed) [-] | 0.003769 | 0.003401 |
| MSE (unnormed) [degC^2] | 0.3281 | 0.2961 |
| MAE (normed) [-] | 0.04008 | 0.04265 |
| MAE (unnormed) [degC] | 0.374 | 0.398 |
| Max Error (normed) [-] | 0.6966 | 0.6482 |
| Max Error (unnormed) [degC] | 6.5 | 6.048 |
| MAPE (normed) [%] | 0.08662 | 0.093 |
| PAT 0.1degC (unnormed) [%] | 70.04 | 79.65 |
| PAT 1.0degC (unnormed) [%] | 9.31 | 7.238 |
| MaskedMAE (normed) [-] | 2706 | 481.5 |
| Shape mismatch (unnormed) [-] | 101.6 | 122 |
| RMSE (normed) [-] | 0.06139 | 0.05832 |
| RMSE (unnormed) [degC] | 0.5728 | 0.5441 |

## Figures

- [bars_step1_test.png](../../analysis/figures/bars_step1_test.png) (local runs, all models of step1)
- [heatmap_test.png](../../analysis/figures/heatmap_test.png) (local runs, all models, all steps)
