# pdebench_darcy · convnext · steady

| Run | |
|---|---|
| Data | [doi:10.18419/darus-2986](https://doi.org/10.18419/darus-2986), version 8.0 |
| Local run | `ml/runs/pdebench_darcy/convnext/steady/seed0/` |
| State | `finished` (status.yaml, updated 2026-08-20T06:34:13+00:00) |
| Epochs | 200 of 200 |
| Optimizer steps | 90000 |
| Parameters | 42,904,321 |
| Model size | 163.7 MB |

## Recipe

Resolved `config.yaml` of the local run.

| | |
|---|---|
| Optimizer | name adamw, lr 0.0005, weight_decay 0.01 |
| Scheduler | name warmup_cosine, warmup_epochs 5, max_epochs ${..epochs} |
| Loss | mse |
| Global batch | 16 |
| Devices x accumulation | 1 x 1 |
| Precision | 32-true, float32 matmul high |
| Normalization | minmax |
| Split | split_seed 0, val_fraction 0.2 |

## Commands

With the current scripts:

```bash
DEVICES=1 ACCUM=1 SEEDS=0 bash scripts/slurm/submit.sh pdebench_darcy convnext steady
SEEDS=0 bash scripts/slurm/submit.sh --evaluate pdebench_darcy convnext steady
just train step=pdebench_darcy model=convnext paradigm=steady seed=0 trainer.accumulate_grad_batches=1
just eval step=pdebench_darcy model=convnext paradigm=steady seed=0
```

## Results: local run

`analysis/results/metrics.csv`, checkpoint `best.ckpt`, evaluated 2026-08-20T06:34:39+00:00.

| Metric | Validation | Test |
|--------|---:|---:|
| nRMSE [-] | 0.02242 | 0.01925 |
| MSE (raw) [-] | 0.0003882 | 0.0002356 |
| MAE (raw) [-] | 0.005991 | 0.004743 |
| Max Error (raw) [-] | 0.3869 | 0.2439 |
| RMSE (raw) [-] | 0.0197 | 0.01535 |
