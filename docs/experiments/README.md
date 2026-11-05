# Experiments

One page per cell with a scored local run (`ml/runs/<step>/<model>/<paradigm>/seed<k>/`, metrics from
`analysis/results/metrics.csv`) or officially published results ([DARUS-6436](https://doi.org/10.18419/DARUS-6436) v1.0, CC BY 4.0:
the models of this repository trained at commit `1eb5e7a`, U-Net and LGCNN with
[JuliaPelzer/Heat-Plume-Prediction](https://github.com/JuliaPelzer/Heat-Plume-Prediction/tree/AllIn1/LGCNN/benchmarkingdata), commit `83bf879`).

Local runs carry the metric keys of their evaluation (`<metric> (normed)`, `PAT 0.1 degC`); the
published files carry the current set ([../overview.md](../overview.md)) with the `(unnormed)` °C keys
and `PAT 1.0degC`.

| Cell | Local run | Published |
|------|-----------|-----------|
| [step1 · cno · steady](step1-cno-steady.md) | `aborted`, 574 epochs | `step1_metrics.yaml` |
| [step1 · convnext · steady](step1-convnext-steady.md) | `finished`, 200 epochs | `step1_metrics.yaml` |
| [step1 · dpot · steady](step1-dpot-steady.md) | `finished`, 500 epochs | `step1_metrics.yaml` |
| [step1 · lgcnn](step1-lgcnn.md) | – | `step1_metrics.yaml` |
| [step1 · scot · steady](step1-scot-steady.md) | `finished`, 400 epochs | `step1_metrics.yaml` |
| [step1 · tfno · steady](step1-tfno-steady.md) | `finished`, 500 epochs | `step1_metrics.yaml` |
| [step1 · unet](step1-unet.md) | – | `step1_metrics.yaml` |
| [step2 · cno · steady](step2-cno-steady.md) | `aborted`, 385 epochs | `step2_metrics.yaml` |
| [step2 · convnext · steady](step2-convnext-steady.md) | `finished`, 200 epochs | `step2_metrics.yaml` |
| [step2 · dpot · steady](step2-dpot-steady.md) | `finished`, 500 epochs | `step2_metrics.yaml` |
| [step2 · lgcnn](step2-lgcnn.md) | – | `step2_metrics.yaml` |
| [step2 · scot · steady](step2-scot-steady.md) | `finished`, 400 epochs | `step2_metrics.yaml` |
| [step2 · unet](step2-unet.md) | – | `step2_metrics.yaml` |
| [step3 · dpot · steady](step3-dpot-steady.md) | – | `step3_metrics.yaml` |
| [step3 · lgcnn](step3-lgcnn.md) | – | `step3_metrics.yaml`, `step3b_metrics.yaml` |
| [step3 · unet](step3-unet.md) | – | `step3_metrics.yaml`, `step3b_metrics.yaml` |
| [pdebench_swe_campaign · cno · steady](pdebench_swe_campaign-cno-steady.md) | `finished`, 1000 epochs | `swe_metrics.yaml` |
| [pdebench_swe_campaign · convnext · steady](pdebench_swe_campaign-convnext-steady.md) | `finished`, 200 epochs | `swe_metrics.yaml` |
| [pdebench_swe_campaign · dpot · steady](pdebench_swe_campaign-dpot-steady.md) | `finished`, 500 epochs | `swe_metrics.yaml` |
| [pdebench_swe_campaign · lgcnn](pdebench_swe_campaign-lgcnn.md) | – | `swe_metrics.yaml` |
| [pdebench_swe_campaign · scot · steady](pdebench_swe_campaign-scot-steady.md) | `finished`, 400 epochs | `swe_metrics.yaml` |
| [pdebench_swe_campaign · tfno · steady](pdebench_swe_campaign-tfno-steady.md) | `finished`, 500 epochs | `swe_metrics.yaml` |
| [pdebench_swe_campaign · unet](pdebench_swe_campaign-unet.md) | – | `swe_metrics.yaml` |
| [pdebench_darcy · convnext · steady](pdebench_darcy-convnext-steady.md) | `finished`, 200 epochs | – |

## Published test metrics

### step1 (`step1_metrics.yaml`)

| Metric | cno | convnext | dpot | lgcnn | scot | tfno | unet |
|--------|---:|---:|---:|---:|---:|---:|---:|
| MSE (normed) [-] | 0.0002589 | 4.83e-05 | 0.0001215 | 1.552e-05 | 0.0001223 | 0.003401 | 0.0001203 |
| MSE (unnormed) [degC^2] | 0.02254 | 0.004205 | 0.01058 | 0.001352 | 0.01065 | 0.2961 | 0.01048 |
| MAE (normed) [-] | 0.006838 | 0.001184 | 0.001548 | 0.0005671 | 0.001368 | 0.04265 | 0.001597 |
| MAE (unnormed) [degC] | 0.06381 | 0.01105 | 0.01444 | 0.005292 | 0.01276 | 0.398 | 0.0149 |
| Max Error (normed) [-] | 0.5724 | 0.3784 | 0.5346 | 0.4125 | 0.5343 | 0.6482 | 0.5344 |
| Max Error (unnormed) [degC] | 5.341 | 3.531 | 4.988 | 3.849 | 4.985 | 6.048 | 4.987 |
| MAPE (normed) [%] | 0.0159 | 0.002876 | 0.004593 | 0.001505 | 0.004214 | 0.093 | 0.004702 |
| PAT 0.1degC (unnormed) [%] | 17.87 | 1.945 | 2.411 | 0.7846 | 2.431 | 79.65 | 2.314 |
| PAT 1.0degC (unnormed) [%] | 0.2029 | 0.08258 | 0.1955 | 0.0262 | 0.197 | 7.238 | 0.1938 |
| MaskedMAE (normed) [-] | 1.952 | 0.72 | 1 | 0.7419 | 1 | 481.5 | 1 |
| Shape mismatch (unnormed) [-] | 13.45 | 0.5712 | 1.001 | 0.2744 | 1 | 122 | 1.009 |
| RMSE (normed) [-] | 0.01609 | 0.00695 | 0.01102 | 0.00394 | 0.01106 | 0.05832 | 0.01097 |
| RMSE (unnormed) [degC] | 0.1501 | 0.06485 | 0.1028 | 0.03676 | 0.1032 | 0.5441 | 0.1024 |

### step2 (`step2_metrics.yaml`)

| Metric | cno | convnext | dpot | lgcnn | scot | unet |
|--------|---:|---:|---:|---:|---:|---:|
| MSE (normed) [-] | 0.000457 | 1.644e-05 | 2.049e-05 | 6.923e-06 | 2.029e-05 | 2.029e-05 |
| MSE (unnormed) [degC^2] | 0.03967 | 0.001427 | 0.001778 | 0.000601 | 0.001761 | 0.001762 |
| MAE (normed) [-] | 0.008306 | 0.0004489 | 0.0006604 | 0.0003154 | 0.0003759 | 0.0004849 |
| MAE (unnormed) [degC] | 0.07738 | 0.004182 | 0.006153 | 0.002938 | 0.003503 | 0.004518 |
| Max Error (normed) [-] | 0.6626 | 0.5785 | 0.5294 | 0.4765 | 0.5282 | 0.5283 |
| Max Error (unnormed) [degC] | 6.173 | 5.39 | 4.932 | 4.439 | 4.921 | 4.922 |
| MAPE (normed) [%] | 0.01799 | 0.001014 | 0.001539 | 0.0007231 | 0.0009274 | 0.001162 |
| PAT 0.1degC (unnormed) [%] | 18.5 | 0.7382 | 0.751 | 0.3314 | 0.7472 | 0.7466 |
| PAT 1.0degC (unnormed) [%] | 0.8947 | 0.0236 | 0.02849 | 0.009055 | 0.02842 | 0.0284 |
| MaskedMAE (normed) [-] | 68.79 | 0.7801 | 1.082 | 0.9022 | 1 | 1 |
| Shape mismatch (unnormed) [-] | 67.82 | 0.908 | 1.019 | 0.8286 | 1 | 1 |
| RMSE (normed) [-] | 0.02138 | 0.004055 | 0.004526 | 0.002631 | 0.004504 | 0.004505 |
| RMSE (unnormed) [degC] | 0.1992 | 0.03778 | 0.04217 | 0.02451 | 0.04196 | 0.04197 |

### step3 (`step3_metrics.yaml`)

| Metric | dpot | lgcnn | unet |
|--------|---:|---:|---:|
| MSE (normed) [-] | 0.003311 | 0.001494 | 0.003357 |
| MSE (unnormed) [degC^2] | 0.3049 | 0.1328 | 0.3092 |
| MAE (normed) [-] | 0.02313 | 0.01642 | 0.02321 |
| MAE (unnormed) [degC] | 0.222 | 0.1548 | 0.2227 |
| Max Error (normed) [-] | 0.5491 | 0.5859 | 0.5276 |
| Max Error (unnormed) [degC] | 5.27 | 5.525 | 5.063 |
| MAPE (normed) [%] | 0.06515 | 0.0416 | 0.06555 |
| PAT 0.1degC (unnormed) [%] | 31.23 | 29.09 | 32.75 |
| PAT 1.0degC (unnormed) [%] | 5.691 | 3.192 | 5.731 |
| MaskedMAE (normed) [-] | 1 | 0.6662 | 1 |
| Shape mismatch (unnormed) [-] | 0.9905 | 0.275 | 1.006 |
| RMSE (normed) [-] | 0.05754 | 0.03865 | 0.05794 |
| RMSE (unnormed) [degC] | 0.5522 | 0.3645 | 0.556 |

### step3 (`step3b_metrics.yaml`)

| Metric | lgcnn | unet |
|--------|---:|---:|
| MAE (normed) [-] | 0.01385 | 0.02814 |
| MAE (unnormed) [degC] | 0.1306 | 0.26 |
| MAPE (normed) [%] | 0.03172 | 3.412e+07 |
| MSE (normed) [-] | 0.0007778 | 0.001818 |
| MSE (unnormed) [degC^2] | 0.06916 | 0.1553 |
| MaskedMAE (normed) [-] | 0.782 | 1.003 |
| Max Error (normed) [-] | 0.5011 | 0.5305 |
| Max Error (unnormed) [degC] | 4.725 | 4.902 |
| PAT 0.1degC (unnormed) [%] | 32.82 | 83.6 |
| PAT 1.0degC (unnormed) [%] | 1.387 | 2.658 |
| RMSE (normed) [-] | 0.02789 | 0.04264 |
| RMSE (unnormed) [degC] | 0.263 | 0.394 |
| Shape mismatch (unnormed) [-] | 0.4137 | 1.092 |

### pdebench_swe_campaign (`swe_metrics.yaml`)

| Metric | cno | convnext | dpot | lgcnn | scot | tfno | unet |
|--------|---:|---:|---:|---:|---:|---:|---:|
| MSE (normed) [-] | 0.001104 | 2.39e-06 | 1.06e-06 | 2.89e-08 | 3.101e-06 | 7.93e-08 | 2.89e-08 |
| MSE (unnormed) [degC^2] | 0.003359 | 7.269e-06 | 3.224e-06 | – | 9.432e-06 | 2.412e-07 | – |
| MAE (normed) [-] | 0.01549 | 0.0008165 | 0.0006126 | 9.371e-05 | 0.000609 | 0.0001899 | 9.371e-05 |
| MAE (unnormed) [degC] | 0.02702 | 0.001424 | 0.001068 | – | 0.001062 | 0.0003312 | – |
| Max Error (normed) [-] | 0.6541 | 0.05086 | 0.02582 | 0.005529 | 0.08701 | 0.004108 | 0.005529 |
| Max Error (unnormed) [degC] | 1.141 | 0.0887 | 0.04503 | – | 0.1518 | 0.007164 | – |
| MAPE (normed) [%] | 1.59e+09 | 0.3496 | 1.477e+07 | – | 0.908 | 5.737e+06 | – |
| RMSE (normed) [-] | 0.03323 | 0.001546 | 0.001029 | 0.00017 | 0.001761 | 0.0002816 | 0.00017 |
| RMSE (unnormed) [degC] | 0.05796 | 0.002696 | 0.001796 | – | 0.003071 | 0.0004912 | – |
| MAE (unnormed) [realUnit] | – | – | – | 9.572e-05 | – | – | 9.572e-05 |
| MSE (unnormed) [realUnit^2] | – | – | – | 3.015e-08 | – | – | 3.015e-08 |
| Max Error (unnormed) [realUnit] | – | – | – | 0.005647 | – | – | 0.005647 |
| RMSE (unnormed) [realUnit] | – | – | – | 0.0001736 | – | – | 0.0001736 |

![Rank heatmap of the local runs, test split](../../analysis/figures/heatmap_test.png)
