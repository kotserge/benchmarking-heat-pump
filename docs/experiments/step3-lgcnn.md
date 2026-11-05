# step3 · lgcnn

| Run | |
|---|---|
| Data | [doi:10.18419/DARUS-5808](https://doi.org/10.18419/DARUS-5808), version 2 |
| Parameters | 41,247,716 |
| Model size | 157.3 MB |
| Trained with | [JuliaPelzer/Heat-Plume-Prediction](https://github.com/JuliaPelzer/Heat-Plume-Prediction/tree/AllIn1/LGCNN/benchmarkingdata), commit `83bf879`; not part of this repository |

## Results: published (`step3_metrics.yaml`)

[DARUS-6436](https://doi.org/10.18419/DARUS-6436) v1.0, `Step_3/LGCNN/step3_metrics.yaml`.

| Metric | Train | Test |
|--------|---:|---:|
| MAE (normed) [-] | 0.009145 | 0.01642 |
| MAE (unnormed) [degC] | 0.08623 | 0.1548 |
| MAPE (normed) [%] | 0.0217 | 0.0416 |
| MSE (normed) [-] | 0.0005215 | 0.001494 |
| MSE (unnormed) [degC^2] | 0.04637 | 0.1328 |
| MaskedMAE (normed) [-] | 0.5744 | 0.6662 |
| Max Error (normed) [-] | 0.4832 | 0.5859 |
| Max Error (unnormed) [degC] | 4.556 | 5.525 |
| PAT 0.1degC (unnormed) [%] | 18.78 | 29.09 |
| PAT 1.0degC (unnormed) [%] | 1.051 | 3.192 |
| RMSE (normed) [-] | 0.02284 | 0.03865 |
| RMSE (unnormed) [degC] | 0.2153 | 0.3645 |
| Shape mismatch (unnormed) [-] | 0.2518 | 0.275 |

## Results: published (`step3b_metrics.yaml`)

[DARUS-6436](https://doi.org/10.18419/DARUS-6436) v1.0, `Step_3/LGCNN/step3b_metrics.yaml`.

| Metric | Test |
|--------|---:|
| MAE (normed) [-] | 0.01385 |
| MAE (unnormed) [degC] | 0.1306 |
| MAPE (normed) [%] | 0.03172 |
| MSE (normed) [-] | 0.0007778 |
| MSE (unnormed) [degC^2] | 0.06916 |
| MaskedMAE (normed) [-] | 0.782 |
| Max Error (normed) [-] | 0.5011 |
| Max Error (unnormed) [degC] | 4.725 |
| PAT 0.1degC (unnormed) [%] | 32.82 |
| PAT 1.0degC (unnormed) [%] | 1.387 |
| RMSE (normed) [-] | 0.02789 |
| RMSE (unnormed) [degC] | 0.263 |
| Shape mismatch (unnormed) [-] | 0.4137 |
