"""Smoke test: the package imports and torch/lightning are resolvable."""

import ml


def test_package_imports() -> None:
    assert isinstance(ml.__version__, str) and ml.__version__


def test_torch_stack_present() -> None:
    import lightning
    import torch

    assert torch.__version__ and lightning.__version__
