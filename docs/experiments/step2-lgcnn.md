# step2 · lgcnn

| Run | |
|---|---|
| Data | [doi:10.18419/DARUS-5807](https://doi.org/10.18419/DARUS-5807), version 3 |
| Parameters | 1,158,756 |
| Model size | 4.4 MB |
| Trained with | [JuliaPelzer/Heat-Plume-Prediction](https://github.com/JuliaPelzer/Heat-Plume-Prediction/tree/AllIn1/LGCNN/benchmarkingdata), commit `83bf879`; not part of this repository |

## Results: published (`step2_metrics.yaml`)

[DARUS-6436](https://doi.org/10.18419/DARUS-6436) v1.0, `Step_2/LGCNN/step2_metrics.yaml`.

| Metric | Train | Test |
|--------|---:|---:|
| MAE (normed) [-] | 0.0002728 | 0.0003154 |
| MAE (unnormed) [degC] | 0.002541 | 0.002938 |
| MAPE (normed) [%] | 0.0006575 | 0.0007231 |
| MSE (normed) [-] | 6.802e-06 | 6.923e-06 |
| MSE (unnormed) [degC^2] | 0.0005904 | 0.000601 |
| MaskedMAE (normed) [-] | 0.7587 | 0.9022 |
| Max Error (normed) [-] | 0.4329 | 0.4765 |
| Max Error (unnormed) [degC] | 4.033 | 4.439 |
| PAT 0.1degC (unnormed) [%] | 0.2299 | 0.3314 |
| PAT 1.0degC (unnormed) [%] | 0.01346 | 0.009055 |
| RMSE (normed) [-] | 0.002608 | 0.002631 |
| RMSE (unnormed) [degC] | 0.0243 | 0.02451 |
| Shape mismatch (unnormed) [-] | 0.2456 | 0.8286 |
