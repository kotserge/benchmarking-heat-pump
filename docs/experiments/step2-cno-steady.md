# step2 · cno · steady

| Run | |
|---|---|
| Data | [doi:10.18419/DARUS-5807](https://doi.org/10.18419/DARUS-5807), version 3 |
| Local run | `ml/runs/step2/cno/steady/seed0/` |
| State | `aborted` (status.yaml, updated 2026-08-22T18:42:32+00:00) |
| Epochs | 385 of 1000 |
| Optimizer steps | 3465 |
| Parameters | 44,957,726 |
| Model size | 171.5 MB |
| Error | RuntimeError: DataLoader worker (pid 763484) is killed by signal: Terminated. |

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
DEVICES=1 ACCUM=32 SEEDS=0 bash scripts/slurm/submit.sh step2 cno steady
SEEDS=0 bash scripts/slurm/submit.sh --evaluate step2 cno steady
just train step=step2 model=cno paradigm=steady seed=0 trainer.accumulate_grad_batches=32
just eval step=step2 model=cno paradigm=steady seed=0
```

## Results: local run

`analysis/results/metrics.csv`, checkpoint `last.ckpt`, evaluated 2026-08-24T11:59:24+00:00.

| Metric | Validation | Test |
|--------|---:|---:|
| MSE (normed) [-] | 0.0004223 | 0.0003967 |
| MAE (normed) [-] | 0.008963 | 0.007738 |
| MAPE (normed) [%] | 0.01814 | 0.01553 |
| RMSE (normed) [-] | 0.02055 | 0.01992 |
| Max Error (normed) [-] | 0.5568 | 0.6173 |
| PAT 0.1 degC [%] | 20.46 | 18.5 |
| MaskedMAE (normed) [-] | 166.4 | 68.79 |
| Shape mismatch (normed) [-] | 139.4 | 67.82 |
| MaskedMAE (normed) [-] (pooled) | 2.141 | 20.43 |
| Shape mismatch (normed) [-] (pooled) | 23.97 | 31.28 |
| n_excluded MaskedMAE (normed) [-] | 3 | 3 |

## Results: published (`step2_metrics.yaml`)

[DARUS-6436](https://doi.org/10.18419/DARUS-6436) v1.0, `Step_2/CNO/step2_metrics.yaml`; checkpoint `last.ckpt`; samples val 67, test 43; label range 5.668 .. 14.98 °C; metrics: Stepwise-Benchmarking-HPs code/{metrics,eval}.py @ 921978d.

| Metric | Validation | Test |
|--------|---:|---:|
| MSE (normed) [-] | 0.0004865 | 0.000457 |
| MSE (unnormed) [degC^2] | 0.04223 | 0.03967 |
| MAE (normed) [-] | 0.00962 | 0.008306 |
| MAE (unnormed) [degC] | 0.08963 | 0.07738 |
| Max Error (normed) [-] | 0.5976 | 0.6626 |
| Max Error (unnormed) [degC] | 5.568 | 6.173 |
| MAPE (normed) [%] | 0.02141 | 0.01799 |
| PAT 0.1degC (unnormed) [%] | 20.46 | 18.5 |
| PAT 1.0degC (unnormed) [%] | 0.6827 | 0.8947 |
| MaskedMAE (normed) [-] | 166.4 | 68.79 |
| Shape mismatch (unnormed) [-] | 139.4 | 67.82 |
| RMSE (normed) [-] | 0.02206 | 0.02138 |
| RMSE (unnormed) [degC] | 0.2055 | 0.1992 |

## Figures

- [bars_step2_test.png](../../analysis/figures/bars_step2_test.png) (local runs, all models of step2)
- [heatmap_test.png](../../analysis/figures/heatmap_test.png) (local runs, all models, all steps)
