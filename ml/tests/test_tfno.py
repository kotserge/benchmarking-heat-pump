"""The vendored TFNO subtree: complete, forward-capable, and factorized."""

from __future__ import annotations

from pathlib import Path

import torch
from omegaconf import DictConfig, OmegaConf

from ml import metrics
from ml.data import batch as b
from ml.models import ModelIO
from ml.models.tfno import build_tfno
from ml.models.tfno.vendor import FNO, TFNO

CONF_DIR = Path(__file__).parents[1] / "conf"


def test_vendored_tfno_forward_shapes_non_square() -> None:
    model = TFNO(n_modes=(8, 4), in_channels=3, out_channels=2, hidden_channels=16)
    out = model(torch.randn(2, 3, 16, 20))
    assert out.shape == (2, 2, 16, 20)
    assert torch.isfinite(out).all()


def test_vendored_tfno_is_smaller_than_dense_fno_and_backpropagates() -> None:
    kwargs = {"n_modes": (8, 8), "in_channels": 1, "out_channels": 1, "hidden_channels": 16}
    tfno_params = sum(p.numel() for p in TFNO(**kwargs).parameters() if p.requires_grad)
    fno_params = sum(p.numel() for p in FNO(**kwargs).parameters() if p.requires_grad)
    assert tfno_params < fno_params  # Tucker factorization is actually active

    # One backward pass: every trainable (incl. factorized) parameter gets a grad.
    model = TFNO(**kwargs)
    model(torch.randn(1, 1, 12, 12)).sum().backward()
    missing = [n for n, p in model.named_parameters() if p.requires_grad and p.grad is None]
    assert not missing


def test_contraction_implementations_are_equivalent() -> None:
    """Check that the "factorized" and "reconstructed" contractions share parameters and outputs."""
    cfg = OmegaConf.load(CONF_DIR / "model" / "tfno.yaml")
    assert isinstance(cfg, DictConfig)
    cfg.hidden_channels, cfg.n_modes, cfg.n_layers = 16, [8, 8], 2
    io = ModelIO(1, 0, 1, grid=(32, 32), static_fields=("c",), series_fields=())
    batch = {b.KEY_INPUTS: torch.randn(2, 1, 32, 32)}

    outputs = {}
    counts = {}
    for implementation in ("factorized", "reconstructed"):
        cfg.implementation = implementation
        torch.manual_seed(0)
        model = build_tfno(cfg, io).eval()
        counts[implementation] = metrics.count_parameters(model)
        with torch.no_grad():
            outputs[implementation] = model(batch)

    assert counts["factorized"] == counts["reconstructed"]
    torch.testing.assert_close(
        outputs["factorized"], outputs["reconstructed"], rtol=1e-5, atol=1e-6
    )


def test_adapter_state_dict_has_no_vendored_metadata_key() -> None:
    """Check that the adapter state dict drops upstream's unprefixed ``_metadata`` key.

    Upstream's BaseModel writes its constructor kwargs there; recursion lifts the key to
    the top level of the Lightning module's dict, where a strict load rejects it.
    """
    cfg = OmegaConf.load(CONF_DIR / "model" / "tfno.yaml")
    assert isinstance(cfg, DictConfig)
    cfg.hidden_channels, cfg.n_modes, cfg.n_layers = 8, [4, 4], 1
    io = ModelIO(1, 0, 1, grid=(32, 32), static_fields=("c",), series_fields=())

    model = build_tfno(cfg, io)
    state = model.state_dict()
    assert "_metadata" not in state

    # And the cleaned dict still loads strictly into a fresh instance.
    build_tfno(cfg, io).load_state_dict(state)
