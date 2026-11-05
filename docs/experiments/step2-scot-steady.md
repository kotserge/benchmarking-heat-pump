# step2 · scot · steady

| Run | |
|---|---|
| Data | [doi:10.18419/DARUS-5807](https://doi.org/10.18419/DARUS-5807), version 3 |
| Local run | `ml/runs/step2/scot/steady/seed0/` |
| State | `finished` (status.yaml, updated 2026-08-21T16:43:46+00:00) |
| Epochs | 400 of 400 |
| Optimizer steps | 2800 |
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
DEVICES=1 ACCUM=40 SEEDS=0 bash scripts/slurm/submit.sh step2 scot steady
SEEDS=0 bash scripts/slurm/submit.sh --evaluate step2 scot steady
just train step=step2 model=scot paradigm=steady seed=0 trainer.accumulate_grad_batches=40
just eval step=step2 model=scot paradigm=steady seed=0
```

## Results: local run

`analysis/results/metrics.csv`, checkpoint `last.ckpt`, evaluated 2026-08-24T12:05:35+00:00.

| Metric | Validation | Test |
|--------|---:|---:|
| MSE (normed) [-] | 5.896e-05 | 1.761e-05 |
| MAE (normed) [-] | 0.0005951 | 0.0003503 |
| MAPE (normed) [%] | 0.001377 | 0.0007482 |
| RMSE (normed) [-] | 0.007679 | 0.004196 |
| Max Error (normed) [-] | 0.4978 | 0.4921 |
| PAT 0.1 degC [%] | 0.9529 | 0.7472 |
| MaskedMAE (normed) [-] | 1 | 1 |
| Shape mismatch (normed) [-] | 1 | 1 |
| MaskedMAE (normed) [-] (pooled) | 1 | 1 |
| Shape mismatch (normed) [-] (pooled) | 1 | 1 |
| n_excluded MaskedMAE (normed) [-] | 3 | 3 |

## Results: published (`step2_metrics.yaml`)

[DARUS-6436](https://doi.org/10.18419/DARUS-6436) v1.0, `Step_2/scOT/step2_metrics.yaml`; checkpoint `last.ckpt`; samples val 67, test 43; label range 5.668 .. 14.98 °C; metrics: Stepwise-Benchmarking-HPs code/{metrics,eval}.py @ 921978d.

| Metric | Validation | Test |
|--------|---:|---:|
| MSE (normed) [-] | 6.793e-05 | 2.029e-05 |
| MSE (unnormed) [degC^2] | 0.005896 | 0.001761 |
| MAE (normed) [-] | 0.0006388 | 0.0003759 |
| MAE (unnormed) [degC] | 0.005951 | 0.003503 |
| Max Error (normed) [-] | 0.5343 | 0.5282 |
| Max Error (unnormed) [degC] | 4.978 | 4.921 |
| MAPE (normed) [%] | 0.002038 | 0.0009274 |
| PAT 0.1degC (unnormed) [%] | 0.9529 | 0.7472 |
| PAT 1.0degC (unnormed) [%] | 0.121 | 0.02842 |
| MaskedMAE (normed) [-] | 1 | 1 |
| Shape mismatch (unnormed) [-] | 1 | 1 |
| RMSE (normed) [-] | 0.008242 | 0.004504 |
| RMSE (unnormed) [degC] | 0.07679 | 0.04196 |

## Figures

- [bars_step2_test.png](../../analysis/figures/bars_step2_test.png) (local runs, all models of step2)
- [heatmap_test.png](../../analysis/figures/heatmap_test.png) (local runs, all models, all steps)
