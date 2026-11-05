# step1 · lgcnn

| Run | |
|---|---|
| Data | [doi:10.18419/DARUS-5806](https://doi.org/10.18419/DARUS-5806), version 3 |
| Parameters | 1,158,756 |
| Model size | 4.4 MB |
| Trained with | [JuliaPelzer/Heat-Plume-Prediction](https://github.com/JuliaPelzer/Heat-Plume-Prediction/tree/AllIn1/LGCNN/benchmarkingdata), commit `83bf879`; not part of this repository |

## Results: published (`step1_metrics.yaml`)

[DARUS-6436](https://doi.org/10.18419/DARUS-6436) v1.0, `Step_1/LGCNN/step1_metrics.yaml`.

| Metric | Train | Test |
|--------|---:|---:|
| MAE (normed) [-] | 0.0003569 | 0.0005671 |
| MAE (unnormed) [degC] | 0.00333 | 0.005292 |
| MAPE (normed) [%] | 0.00101 | 0.001505 |
| MSE (normed) [-] | 1.191e-05 | 1.552e-05 |
| MSE (unnormed) [degC^2] | 0.001037 | 0.001352 |
| MaskedMAE (normed) [-] | 0.6668 | 0.7419 |
| Max Error (normed) [-] | 0.4466 | 0.4125 |
| Max Error (unnormed) [degC] | 4.167 | 3.849 |
| PAT 0.1degC (unnormed) [%] | 0.3758 | 0.7846 |
| PAT 1.0degC (unnormed) [%] | 0.02581 | 0.0262 |
| RMSE (normed) [-] | 0.003451 | 0.00394 |
| RMSE (unnormed) [degC] | 0.0322 | 0.03676 |
| Shape mismatch (unnormed) [-] | 0.1446 | 0.2744 |
