# step1 · cno · steady

| Run | |
|---|---|
| Data | [doi:10.18419/DARUS-5806](https://doi.org/10.18419/DARUS-5806), version 3 |
| Local run | `ml/runs/step1/cno/steady/seed0/` |
| State | `aborted` (status.yaml, updated 2026-08-22T18:33:31+00:00) |
| Epochs | 574 of 1000 |
| Optimizer steps | 13203 |
| Parameters | 44,957,726 |
| Model size | 171.5 MB |
| Error | RuntimeError: DataLoader worker (pid 4047482) is killed by signal: Terminated. |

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
DEVICES=1 ACCUM=32 SEEDS=0 bash scripts/slurm/submit.sh step1 cno steady
SEEDS=0 bash scripts/slurm/submit.sh --evaluate step1 cno steady
just train step=step1 model=cno paradigm=steady seed=0 trainer.accumulate_grad_batches=32
just eval step=step1 model=cno paradigm=steady seed=0
```

## Results: local run

`analysis/results/metrics.csv`, checkpoint `last.ckpt`, evaluated 2026-08-24T11:44:49+00:00.

| Metric | Validation | Test |
|--------|---:|---:|
| MSE (normed) [-] | 0.0002855 | 0.0002254 |
| MAE (normed) [-] | 0.00701 | 0.006381 |
| MAPE (normed) [%] | 0.01426 | 0.0131 |
| RMSE (normed) [-] | 0.0169 | 0.01501 |
| Max Error (normed) [-] | 0.557 | 0.5341 |
| PAT 0.1 degC [%] | 18.4 | 17.87 |
| MaskedMAE (normed) [-] | 358.3 | 1.952 |
| Shape mismatch (normed) [-] | 24.02 | 13.45 |
| MaskedMAE (normed) [-] (pooled) | 1.403 | 1.002 |
| Shape mismatch (normed) [-] (pooled) | 6.538 | 5.83 |
| n_excluded MaskedMAE (normed) [-] | 10 | 3 |

## Results: published (`step1_metrics.yaml`)

[DARUS-6436](https://doi.org/10.18419/DARUS-6436) v1.0, `Step_1/CNO/step1_metrics.yaml`; checkpoint `last.ckpt`; samples val 177, test 98; label range 5.655 .. 14.99 °C; metrics: Stepwise-Benchmarking-HPs code/{metrics,eval}.py @ 921978d.

| Metric | Validation | Test |
|--------|---:|---:|
| MSE (normed) [-] | 0.0003279 | 0.0002589 |
| MSE (unnormed) [degC^2] | 0.02855 | 0.02254 |
| MAE (normed) [-] | 0.007513 | 0.006838 |
| MAE (unnormed) [degC] | 0.0701 | 0.06381 |
| Max Error (normed) [-] | 0.597 | 0.5724 |
| Max Error (unnormed) [degC] | 5.57 | 5.341 |
| MAPE (normed) [%] | 0.01676 | 0.0159 |
| PAT 0.1degC (unnormed) [%] | 18.4 | 17.87 |
| PAT 1.0degC (unnormed) [%] | 0.3041 | 0.2029 |
| MaskedMAE (normed) [-] | 358.3 | 1.952 |
| Shape mismatch (unnormed) [-] | 24.02 | 13.45 |
| RMSE (normed) [-] | 0.01811 | 0.01609 |
| RMSE (unnormed) [degC] | 0.169 | 0.1501 |

## Figures

- [bars_step1_test.png](../../analysis/figures/bars_step1_test.png) (local runs, all models of step1)
- [heatmap_test.png](../../analysis/figures/heatmap_test.png) (local runs, all models, all steps)
