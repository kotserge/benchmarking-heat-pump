"""Hydra console entry points of the pipeline.

``data-manifest``, ``data-fetch``, ``data-labels`` and ``data-convert``, one per
concern, all reading the ``data/conf/`` config tree.
"""

from pathlib import Path

# Absolute path: a relative config_path resolves as a module for console scripts and fails
CONFIG_PATH = str(Path(__file__).resolve().parents[3] / "conf")
