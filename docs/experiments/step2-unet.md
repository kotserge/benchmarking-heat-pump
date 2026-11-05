# step2 · unet

| Run | |
|---|---|
| Data | [doi:10.18419/DARUS-5807](https://doi.org/10.18419/DARUS-5807), version 3 |
| Parameters | 1,156,404 |
| Model size | 4.4 MB |
| Trained with | [JuliaPelzer/Heat-Plume-Prediction](https://github.com/JuliaPelzer/Heat-Plume-Prediction/tree/AllIn1/LGCNN/benchmarkingdata), commit `83bf879`; not part of this repository |

## Results: published (`step2_metrics.yaml`)

[DARUS-6436](https://doi.org/10.18419/DARUS-6436) v1.0, `Step_2/UNet/step2_metrics.yaml`.

| Metric | Train | Test |
|--------|---:|---:|
| MAE (normed) [-] | 0.0006894 | 0.0004849 |
| MAE (unnormed) [degC] | 0.006423 | 0.004518 |
| MAPE (normed) [%] | 0.001828 | 0.001162 |
| MSE (normed) [-] | 4.574e-05 | 2.029e-05 |
| MSE (unnormed) [degC^2] | 0.00397 | 0.001762 |
| MaskedMAE (normed) [-] | 1 | 1 |
| Max Error (normed) [-] | 0.5352 | 0.5283 |
| Max Error (unnormed) [degC] | 4.986 | 4.922 |
| PAT 0.1degC (unnormed) [%] | 1.048 | 0.7466 |
| PAT 1.0degC (unnormed) [%] | 0.07877 | 0.0284 |
| RMSE (normed) [-] | 0.006763 | 0.004505 |
| RMSE (unnormed) [degC] | 0.06301 | 0.04197 |
| Shape mismatch (unnormed) [-] | 1 | 1 |
