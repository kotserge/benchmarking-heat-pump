# step1 · scot · steady

| Run | |
|---|---|
| Data | [doi:10.18419/DARUS-5806](https://doi.org/10.18419/DARUS-5806), version 3 |
| Local run | `ml/runs/step1/scot/steady/seed0/` |
| State | `finished` (status.yaml, updated 2026-08-21T18:54:24+00:00) |
| Epochs | 400 of 400 |
| Optimizer steps | 7200 |
| Parameters | 39,853,076 |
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
DEVICES=1 ACCUM=40 SEEDS=0 bash scripts/slurm/submit.sh step1 scot steady
SEEDS=0 bash scripts/slurm/submit.sh --evaluate step1 scot steady
just train step=step1 model=scot paradigm=steady seed=0 trainer.accumulate_grad_batches=40
just eval step=step1 model=scot paradigm=steady seed=0
```

## Results: local run

`analysis/results/metrics.csv`, checkpoint `last.ckpt`, evaluated 2026-08-24T11:25:28+00:00.

| Metric | Validation | Test |
|--------|---:|---:|
| MSE (normed) [-] | 9.394e-05 | 0.0001065 |
| MAE (normed) [-] | 0.001179 | 0.001276 |
| MAPE (normed) [%] | 0.002622 | 0.002923 |
| RMSE (normed) [-] | 0.009692 | 0.01032 |
| Max Error (normed) [-] | 0.497 | 0.4985 |
| PAT 0.1 degC [%] | 2.198 | 2.431 |
| MaskedMAE (normed) [-] | 1 | 1 |
| Shape mismatch (normed) [-] | 1 | 1 |
| MaskedMAE (normed) [-] (pooled) | 1 | 1 |
| Shape mismatch (normed) [-] (pooled) | 1 | 1 |
| n_excluded MaskedMAE (normed) [-] | 10 | 3 |

## Results: published (`step1_metrics.yaml`)

[DARUS-6436](https://doi.org/10.18419/DARUS-6436) v1.0, `Step_1/scOT/step1_metrics.yaml`; checkpoint `last.ckpt`; samples val 177, test 98; label range 5.655 .. 14.99 °C; metrics: Stepwise-Benchmarking-HPs code/{metrics,eval}.py @ 921978d.

| Metric | Validation | Test |
|--------|---:|---:|
| MSE (normed) [-] | 0.0001079 | 0.0001223 |
| MSE (unnormed) [degC^2] | 0.009394 | 0.01065 |
| MAE (normed) [-] | 0.001263 | 0.001368 |
| MAE (unnormed) [degC] | 0.01179 | 0.01276 |
| Max Error (normed) [-] | 0.5327 | 0.5343 |
| Max Error (unnormed) [degC] | 4.97 | 4.985 |
| MAPE (normed) [%] | 0.003387 | 0.004214 |
| PAT 0.1degC (unnormed) [%] | 2.198 | 2.431 |
| PAT 1.0degC (unnormed) [%] | 0.1744 | 0.197 |
| MaskedMAE (normed) [-] | 1 | 1 |
| Shape mismatch (unnormed) [-] | 1 | 1 |
| RMSE (normed) [-] | 0.01039 | 0.01106 |
| RMSE (unnormed) [degC] | 0.09692 | 0.1032 |

## Figures

- [bars_step1_test.png](../../analysis/figures/bars_step1_test.png) (local runs, all models of step1)
- [heatmap_test.png](../../analysis/figures/heatmap_test.png) (local runs, all models, all steps)
