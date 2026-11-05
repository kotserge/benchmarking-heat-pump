"""The evaluation pipeline: trained runs -> results files + prediction tensors.

`core` turns one run (addressed by identity or directory) into
``run_dir/eval/<step>_metrics.yaml`` and ``predictions_<split>.h5``; `cli` is the
``ml-eval`` entry.
"""
