"""The training harness: shared mechanism, per-model policy from config.

`_base` holds everything paradigm-independent (config-driven optimizer/scheduler/
loss, batchwise metric accumulation); `steady` and `rollout` are the two paradigm
modules; `train` is the `ml-train` Hydra entry.
"""
