# Data splits

| Split | Heat pumps | PDEBench |
|-------|------------|----------|
| train | `<step>_train.h5`: the published training datapoints | 90 % of the samples |
| validation | carved from train by `ml` (below) | carved from train by `ml` (below) |
| test | `<step>_test.h5` (inputs only) and `<step>_test_labeled.h5` (with the restricted labels) | 10 %, labeled: Darcy's first samples, shallow water's last sorted sample groups |

- **Validation** is a seeded by-trajectory split of the training file (`ml.data.split`):
  `val_fraction=0.2` of the trajectories, permuted by `split_seed=0`. Whole trajectories go to one
  side, so no window of a validation trajectory is trained on; both paradigms share the split.
- **Test** is never seen in training. `ml-eval` always scores validation, writes test predictions
  when the inputs-only file exists, and test metrics only with a labeled test file.
- The PDEBench test fraction follows the PDEBench reference loaders' 90/10 convention.
