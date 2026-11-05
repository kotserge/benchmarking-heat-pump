# step3 · dpot · steady

| Run | |
|---|---|
| Data | [doi:10.18419/DARUS-5808](https://doi.org/10.18419/DARUS-5808), version 2 |
| Parameters | 45,056,936 |
| Model size | 171.9 MB |

## Commands

With the current scripts:

```bash
SEEDS=0 bash scripts/slurm/submit.sh step3 dpot steady
SEEDS=0 bash scripts/slurm/submit.sh --evaluate step3 dpot steady
just train step=step3 model=dpot paradigm=steady seed=0
just eval step=step3 model=dpot paradigm=steady seed=0
```

## Results: published (`step3_metrics.yaml`)

[DARUS-6436](https://doi.org/10.18419/DARUS-6436) v1.0, `Step_3/DPOT/step3_metrics.yaml`; checkpoint `last.ckpt`; samples val 4, train 19, test 2; label range 5.404 .. 15 °C; metrics: Stepwise-Benchmarking-HPs code/{metrics,eval}.py @ 921978d.

| Metric | Train | Validation | Test |
|--------|---:|---:|---:|
| MSE (normed) [-] | 0.002616 | 0.002054 | 0.003311 |
| MSE (unnormed) [degC^2] | 0.2409 | 0.1892 | 0.3049 |
| MAE (normed) [-] | 0.02138 | 0.02045 | 0.02313 |
| MAE (unnormed) [degC] | 0.2052 | 0.1962 | 0.222 |
| Max Error (normed) [-] | 1.418 | 0.5838 | 0.5491 |
| Max Error (unnormed) [degC] | 13.61 | 5.602 | 5.27 |
| MAPE (normed) [%] | 0.05696 | 0.0505 | 0.06515 |
| PAT 0.1degC (unnormed) [%] | 29.37 | 33.36 | 31.23 |
| PAT 1.0degC (unnormed) [%] | 5.046 | 4.198 | 5.691 |
| MaskedMAE (normed) [-] | 1 | 1 | 1 |
| Shape mismatch (unnormed) [-] | – | 1.008 | 0.9905 |
| RMSE (normed) [-] | 0.05114 | 0.04532 | 0.05754 |
| RMSE (unnormed) [degC] | 0.4908 | 0.435 | 0.5522 |
