# step1 · unet

| Run | |
|---|---|
| Data | [doi:10.18419/DARUS-5806](https://doi.org/10.18419/DARUS-5806), version 3 |
| Parameters | 1,156,404 |
| Model size | 4.4 MB |
| Trained with | [JuliaPelzer/Heat-Plume-Prediction](https://github.com/JuliaPelzer/Heat-Plume-Prediction/tree/AllIn1/LGCNN/benchmarkingdata), commit `83bf879`; not part of this repository |

## Results: published (`step1_metrics.yaml`)

[DARUS-6436](https://doi.org/10.18419/DARUS-6436) v1.0, `Step_1/UNet/step1_metrics.yaml`.

| Metric | Test |
|--------|---:|
| MAE (normed) [-] | 0.001597 |
| MAE (unnormed) [degC] | 0.0149 |
| MAPE (normed) [%] | 0.004702 |
| MSE (normed) [-] | 0.0001203 |
| MSE (unnormed) [degC^2] | 0.01048 |
| MaskedMAE (normed) [-] | 1 |
| Max Error (normed) [-] | 0.5344 |
| Max Error (unnormed) [degC] | 4.987 |
| PAT 0.1degC (unnormed) [%] | 2.314 |
| PAT 1.0degC (unnormed) [%] | 0.1938 |
| RMSE (normed) [-] | 0.01097 |
| RMSE (unnormed) [degC] | 0.1024 |
| Shape mismatch (unnormed) [-] | 1.009 |
