# step2 · dpot · steady

| Run | |
|---|---|
| Data | [doi:10.18419/DARUS-5807](https://doi.org/10.18419/DARUS-5807), version 3 |
| Local run | `ml/runs/step2/dpot/steady/seed0/` |
| State | `finished` (status.yaml, updated 2026-08-21T09:31:17+00:00) |
| Epochs | 500 of 500 |
| Optimizer steps | 1000 |
| Parameters | 43,387,816 |
| Model size | 165.5 MB |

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
DEVICES=1 ACCUM=160 SEEDS=0 bash scripts/slurm/submit.sh step2 dpot steady
SEEDS=0 bash scripts/slurm/submit.sh --evaluate step2 dpot steady
just train step=step2 model=dpot paradigm=steady seed=0 trainer.accumulate_grad_batches=160
just eval step=step2 model=dpot paradigm=steady seed=0
```

## Results: local run

`analysis/results/metrics.csv`, checkpoint `last.ckpt`, evaluated 2026-08-24T12:11:01+00:00.

| Metric | Validation | Test |
|--------|---:|---:|
| MSE (normed) [-] | 5.909e-05 | 1.778e-05 |
| MAE (normed) [-] | 0.0008549 | 0.0006153 |
| MAPE (normed) [%] | 0.001897 | 0.001278 |
| RMSE (normed) [-] | 0.007687 | 0.004217 |
| Max Error (normed) [-] | 0.4982 | 0.4932 |
| PAT 0.1 degC [%] | 0.9541 | 0.751 |
| MaskedMAE (normed) [-] | 1.143 | 1.082 |
| Shape mismatch (normed) [-] | 1.009 | 1.019 |
| MaskedMAE (normed) [-] (pooled) | 1 | 1.002 |
| Shape mismatch (normed) [-] (pooled) | 1.002 | 1.005 |
| n_excluded MaskedMAE (normed) [-] | 3 | 3 |

## Results: published (`step2_metrics.yaml`)

[DARUS-6436](https://doi.org/10.18419/DARUS-6436) v1.0, `Step_2/DPOT/step2_metrics.yaml`; checkpoint `last.ckpt`; samples val 67, test 43; label range 5.668 .. 14.98 °C; metrics: Stepwise-Benchmarking-HPs code/{metrics,eval}.py @ 921978d.

| Metric | Validation | Test |
|--------|---:|---:|
| MSE (normed) [-] | 6.807e-05 | 2.049e-05 |
| MSE (unnormed) [degC^2] | 0.005909 | 0.001778 |
| MAE (normed) [-] | 0.0009176 | 0.0006604 |
| MAE (unnormed) [degC] | 0.008549 | 0.006153 |
| Max Error (normed) [-] | 0.5348 | 0.5294 |
| Max Error (unnormed) [degC] | 4.982 | 4.932 |
| MAPE (normed) [%] | 0.002637 | 0.001539 |
| PAT 0.1degC (unnormed) [%] | 0.9541 | 0.751 |
| PAT 1.0degC (unnormed) [%] | 0.1211 | 0.02849 |
| MaskedMAE (normed) [-] | 1.143 | 1.082 |
| Shape mismatch (unnormed) [-] | 1.009 | 1.019 |
| RMSE (normed) [-] | 0.008251 | 0.004526 |
| RMSE (unnormed) [degC] | 0.07687 | 0.04217 |

## Figures

- [bars_step2_test.png](../../analysis/figures/bars_step2_test.png) (local runs, all models of step2)
- [heatmap_test.png](../../analysis/figures/heatmap_test.png) (local runs, all models, all steps)
