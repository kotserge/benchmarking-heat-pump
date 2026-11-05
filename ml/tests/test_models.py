"""The model registry: lookup, paradigm support, shapes, and the budget check."""

from __future__ import annotations

from pathlib import Path

import pytest
import torch
from omegaconf import DictConfig, OmegaConf
from torch import nn

from ml.data import batch as b
from ml.models import MODELS, ModelIO, ModelSpec, build_model
from ml.models.avit import build_avit
from ml.models.cno import build_cno
from ml.models.convnext import build_convnext
from ml.models.dpot import build_dpot
from ml.models.ffno import build_ffno
from ml.models.scot import build_scot
from ml.models.tfno import build_tfno

CONF_DIR = Path(__file__).parents[1] / "conf"
STATICS = (
    "conductivity",
    "hydraulic_head",
    "aquifer_thickness",
    "darcy_x",
    "darcy_y",
    "well_flow_rates",
)


def _io(static: int, state: int, out: int, grid: tuple[int, int] = (8, 12)) -> ModelIO:
    """Test ModelIO with consistent field names for the static channel count."""
    return ModelIO(static, state, out, grid=grid, static_fields=STATICS[:static])


BUDGET = OmegaConf.create({"target_params": 44_000_000, "tolerance": 0.10})
DEBUG_CFG = OmegaConf.create({"name": "debug_cnn", "hidden": 32, "budget_check": False})

# Tiny architectures for shape/wiring tests, built directly to bypass build_model's budget check
TINY_TFNO_CFG = OmegaConf.create(
    {
        "name": "tfno",
        "hidden_channels": 8,
        "n_modes": [4, 4],
        "n_layers": 2,
        "factorization": "tucker",
        "rank": 0.1,
        "domain_padding": None,
    }
)
TINY_CONVNEXT_CFG = OmegaConf.create(
    {
        "name": "convnext",
        "init_features": 8,
        "stages": 2,  # grids must divide 2^stages -> 4 here
        "blocks_per_stage": 1,
        "blocks_at_neck": 1,
    }
)
TINY_FFNO_CFG = OmegaConf.create(
    {"name": "ffno", "width": 8, "modes": 4, "n_layers": 2, "noise_std": 0.01}
)
TINY_CNO_CFG = OmegaConf.create(
    {
        "name": "cno",
        "channel_multiplier": 8,
        "N_layers": 2,  # grid axes must divide 2^N_layers -> 4 here
        "N_res": 1,
        "N_res_neck": 1,
        "use_bn": True,
    }
)
TINY_SCOT_CFG = OmegaConf.create(
    {
        "name": "scot",
        "embed_dim": 6,
        "depths": [1, 1, 1, 1],
        "num_heads": [1, 2, 3, 6],
        "window_size": 4,
        "skip_connections": [1, 1, 1, 0],
    }
)
SCOT_GRID = (32, 64)  # scot's pyramid needs axes divisible by 32
TINY_DPOT_CFG = OmegaConf.create(
    {
        "name": "dpot",
        "embed_dim": 8,  # GroupNorm(8, width) demands divisibility by 8
        "depth": 1,
        "patch_size": 4,
        "modes": 2,  # ceiling at grid (8, 12): min(2, 3 // 2 + 1) = 2
        "n_blocks": 4,
        "mlp_ratio": 1.0,
        "time_agg": "exp_mlp",
        "noise_scale": 5.0e-4,
    }
)


def _scot_ar_sample(batch_size: int = 2) -> dict[str, torch.Tensor]:
    return {
        b.KEY_INPUTS: torch.zeros(batch_size, 6, *SCOT_GRID),
        b.KEY_STATE_IN: torch.zeros(batch_size, 1, *SCOT_GRID),
        b.KEY_INJECTION_FLOW: torch.zeros(batch_size, 2),
        b.KEY_INJECTION_TEMPERATURE: torch.zeros(batch_size, 2),
    }


def _ar_sample(batch_size: int = 2) -> dict[str, torch.Tensor]:
    return {
        b.KEY_INPUTS: torch.zeros(batch_size, 6, 8, 12),
        b.KEY_STATE_IN: torch.zeros(batch_size, 1, 8, 12),
        b.KEY_INJECTION_FLOW: torch.zeros(batch_size, 2),
        b.KEY_INJECTION_TEMPERATURE: torch.zeros(batch_size, 2),
    }


def test_unknown_model_and_unsupported_paradigm_raise(monkeypatch) -> None:
    with pytest.raises(KeyError, match="unknown model"):
        build_model(
            OmegaConf.create({"name": "nope"}),
            BUDGET,
            paradigm="steady",
            io=_io(6, 0, 4, grid=(8, 12)),
        )

    steady_only = {"debug_cnn": ModelSpec(MODELS["debug_cnn"].build, frozenset({"steady"}))}
    monkeypatch.setattr("ml.models.MODELS", steady_only)
    with pytest.raises(ValueError, match="does not support paradigm"):
        build_model(DEBUG_CFG, BUDGET, paradigm="ar", io=_io(6, 1, 1, grid=(8, 12)))


def test_debug_cnn_shapes_both_paradigms() -> None:
    steady = build_model(DEBUG_CFG, BUDGET, paradigm="steady", io=_io(3, 0, 4, grid=(8, 12)))
    prediction = steady({b.KEY_INPUTS: torch.zeros(2, 3, 8, 10)})
    assert prediction.shape == (2, 4, 8, 10)

    ar = build_model(DEBUG_CFG, BUDGET, paradigm="ar", io=_io(3, 2, 1, grid=(8, 12)))
    prediction = ar(
        {b.KEY_INPUTS: torch.zeros(2, 3, 8, 10), b.KEY_STATE_IN: torch.zeros(2, 2, 8, 10)}
    )
    assert prediction.shape == (2, 1, 8, 10)

    # Debug stays tiny — it exists to exercise the loop, not to model.
    n_params = sum(p.numel() for p in steady.parameters())
    assert n_params < 100_000


def test_budget_check_enforces_tolerance(monkeypatch) -> None:
    # A stub model with exactly 8 trainable parameters (3*2 weights + 2 biases).
    stub = ModelSpec(lambda cfg, io: nn.Linear(3, 2), frozenset({"steady"}))
    monkeypatch.setattr("ml.models.MODELS", {"stub": stub})
    io = _io(1, 0, 1, grid=(8, 12))

    checked = OmegaConf.create({"name": "stub", "budget_check": True})
    within = OmegaConf.create({"target_params": 8, "tolerance": 0.10})
    build_model(checked, within, paradigm="steady", io=io)  # 8 == target -> passes

    outside = OmegaConf.create({"target_params": 10, "tolerance": 0.10})
    with pytest.raises(ValueError, match="outside the budget"):
        build_model(checked, outside, paradigm="steady", io=io)

    # Opting out (debug models) skips enforcement entirely.
    exempt = OmegaConf.create({"name": "stub", "budget_check": False})
    build_model(exempt, outside, paradigm="steady", io=io)


def test_budget_check_defaults_to_on(monkeypatch) -> None:
    stub = ModelSpec(lambda cfg, io: nn.Linear(3, 2), frozenset({"steady"}))
    monkeypatch.setattr("ml.models.MODELS", {"stub": stub})

    no_flag = OmegaConf.create({"name": "stub"})
    with pytest.raises(ValueError, match="outside the budget"):
        build_model(no_flag, BUDGET, paradigm="steady", io=_io(1, 0, 1, grid=(8, 12)))


def test_model_io_carries_the_run_grid_and_fields(make_step_file, tmp_path) -> None:
    # Grid from the step file's coordinates; static field names in channel order.
    from conftest import NX, NY, STATIC_FIELDS, make_run_config

    from ml.data.stepfile import StepFile
    from ml.training.setup import model_io

    train_file, _ = make_step_file(with_state=True)
    cfg = make_run_config(train_file, tmp_path / "runs")
    io = model_io(StepFile(train_file), cfg, "steady")
    assert io.grid == (NX, NY)
    assert io.static_fields == tuple(name for name, _, _ in STATIC_FIELDS)


def test_shared_input_assembly_contract() -> None:
    """Check that steady passes statics through and AR orders state, statics, conditioning."""
    from ml.models._inputs import assemble_inputs, input_channels

    steady_io, ar_io = _io(6, 0, 4, grid=(8, 12)), _io(6, 1, 1, grid=(8, 12))
    assert input_channels(steady_io) == 6
    assert input_channels(ar_io) == 1 + 6 + 4

    statics = torch.randn(2, 6, 3, 5)
    assert torch.equal(assemble_inputs({b.KEY_INPUTS: statics}, use_state=False), statics)

    state = torch.randn(2, 1, 3, 5)
    assembled = assemble_inputs(
        {
            b.KEY_INPUTS: statics,
            b.KEY_STATE_IN: state,
            b.KEY_INJECTION_FLOW: torch.tensor([[0.1, 0.2], [0.3, 0.4]]),
            b.KEY_INJECTION_TEMPERATURE: torch.tensor([[0.5, 0.6], [0.7, 0.8]]),
        },
        use_state=True,
    )
    assert assembled.shape == (2, 11, 3, 5)
    assert torch.equal(assembled[:, :1], state)
    assert torch.equal(assembled[:, 1:7], statics)
    assert (assembled[0, 7] == 0.1).all() and (assembled[1, 10] == 0.8).all()


def test_tfno_adapter_shapes_both_paradigms() -> None:
    steady = build_tfno(TINY_TFNO_CFG, _io(6, 0, 4, grid=(8, 12)))
    prediction = steady({b.KEY_INPUTS: torch.zeros(2, 6, 8, 12)})
    assert prediction.shape == (2, 4, 8, 12)

    ar = build_tfno(TINY_TFNO_CFG, _io(6, 1, 1, grid=(8, 12)))
    prediction = ar(
        {
            b.KEY_INPUTS: torch.zeros(2, 6, 8, 12),
            b.KEY_STATE_IN: torch.zeros(2, 1, 8, 12),
            b.KEY_INJECTION_FLOW: torch.zeros(2, 2),
            b.KEY_INJECTION_TEMPERATURE: torch.zeros(2, 2),
        }
    )
    assert prediction.shape == (2, 1, 8, 12)


def test_tfno_ar_conditioning_reaches_the_model() -> None:
    """Check that changing only the injection values changes the AR prediction."""
    ar = build_tfno(TINY_TFNO_CFG, _io(6, 1, 1, grid=(8, 12)))
    sample = {
        b.KEY_INPUTS: torch.zeros(1, 6, 8, 12),
        b.KEY_STATE_IN: torch.zeros(1, 1, 8, 12),
        b.KEY_INJECTION_FLOW: torch.zeros(1, 2),
        b.KEY_INJECTION_TEMPERATURE: torch.zeros(1, 2),
    }
    with torch.no_grad():
        reference = ar(sample)
        perturbed = ar(sample | {b.KEY_INJECTION_FLOW: torch.ones(1, 2)})
    assert not torch.allclose(reference, perturbed)


def test_convnext_adapter_shapes_both_paradigms() -> None:
    steady = build_convnext(TINY_CONVNEXT_CFG, _io(6, 0, 4, grid=(8, 12)))
    prediction = steady({b.KEY_INPUTS: torch.zeros(2, 6, 8, 12)})
    assert prediction.shape == (2, 4, 8, 12)

    ar = build_convnext(TINY_CONVNEXT_CFG, _io(6, 1, 1, grid=(8, 12)))
    prediction = ar(
        {
            b.KEY_INPUTS: torch.zeros(2, 6, 8, 12),
            b.KEY_STATE_IN: torch.zeros(2, 1, 8, 12),
            b.KEY_INJECTION_FLOW: torch.zeros(2, 2),
            b.KEY_INJECTION_TEMPERATURE: torch.zeros(2, 2),
        }
    )
    assert prediction.shape == (2, 1, 8, 12)


def test_convnext_ar_conditioning_reaches_the_model() -> None:
    # Same wiring check as the TFNO adapter.
    ar = build_convnext(TINY_CONVNEXT_CFG, _io(6, 1, 1, grid=(8, 12)))
    sample = {
        b.KEY_INPUTS: torch.zeros(1, 6, 8, 12),
        b.KEY_STATE_IN: torch.zeros(1, 1, 8, 12),
        b.KEY_INJECTION_FLOW: torch.zeros(1, 2),
        b.KEY_INJECTION_TEMPERATURE: torch.zeros(1, 2),
    }
    with torch.no_grad():
        reference = ar(sample)
        perturbed = ar(sample | {b.KEY_INJECTION_FLOW: torch.ones(1, 2)})
    assert not torch.allclose(reference, perturbed)


def test_ffno_adapter_shapes_both_paradigms() -> None:
    steady = build_ffno(TINY_FFNO_CFG, _io(6, 0, 4, grid=(8, 12)))
    prediction = steady({b.KEY_INPUTS: torch.zeros(2, 6, 8, 12)})
    assert prediction.shape == (2, 4, 8, 12)

    ar = build_ffno(TINY_FFNO_CFG, _io(6, 1, 1, grid=(8, 12)))
    prediction = ar(_ar_sample())
    assert prediction.shape == (2, 1, 8, 12)


def test_ffno_ar_conditioning_reaches_the_model() -> None:
    ar = build_ffno(TINY_FFNO_CFG, _io(6, 1, 1, grid=(8, 12))).eval()
    sample = _ar_sample(batch_size=1)
    with torch.no_grad():
        reference = ar(sample)
        perturbed = ar(sample | {b.KEY_INJECTION_FLOW: torch.ones(1, 2)})
    assert not torch.allclose(reference, perturbed)


def test_ffno_noise_is_training_gated() -> None:
    # Train mode: the state noise makes repeated calls differ; eval: deterministic.
    ar = build_ffno(TINY_FFNO_CFG, _io(6, 1, 1, grid=(8, 12)))
    sample = _ar_sample(batch_size=1)

    ar.train()
    with torch.no_grad():
        assert not torch.allclose(ar(sample), ar(sample))

    ar.eval()
    with torch.no_grad():
        assert torch.allclose(ar(sample), ar(sample))


def test_ffno_noise_also_reaches_the_steady_path() -> None:
    """Check that steady outputs differ between calls in train mode and match in eval mode."""
    steady = build_ffno(TINY_FFNO_CFG, _io(6, 0, 4, grid=(8, 12)))
    sample = {b.KEY_INPUTS: torch.randn(1, 6, 8, 12)}

    steady.train()
    with torch.no_grad():
        assert not torch.allclose(steady(sample), steady(sample))

    steady.eval()
    with torch.no_grad():
        assert torch.allclose(steady(sample), steady(sample))

    # The caller's batch is never mutated in place — the adapter rebuilds the dict.
    before = sample[b.KEY_INPUTS].clone()
    steady.train()
    with torch.no_grad():
        steady(sample)
    torch.testing.assert_close(sample[b.KEY_INPUTS], before)


def test_cno_adapter_shapes_both_paradigms() -> None:
    steady = build_cno(TINY_CNO_CFG, _io(6, 0, 4, grid=(8, 12)))
    prediction = steady({b.KEY_INPUTS: torch.zeros(2, 6, 8, 12)})
    assert prediction.shape == (2, 4, 8, 12)

    ar = build_cno(TINY_CNO_CFG, _io(6, 1, 1, grid=(8, 12)))
    prediction = ar(_ar_sample())
    assert prediction.shape == (2, 1, 8, 12)


def test_cno_ar_conditioning_reaches_the_model() -> None:
    ar = build_cno(TINY_CNO_CFG, _io(6, 1, 1, grid=(8, 12))).eval()
    sample = _ar_sample(batch_size=1)
    with torch.no_grad():
        reference = ar(sample)
        perturbed = ar(sample | {b.KEY_INJECTION_FLOW: torch.ones(1, 2)})
    assert not torch.allclose(reference, perturbed)


def test_cno_rejects_indivisible_grids() -> None:
    # 10 % 2^2 != 0 — the builder raises instead of flooring.
    with pytest.raises(ValueError, match="divisible by 2\\^N_layers"):
        build_cno(TINY_CNO_CFG, _io(6, 0, 4, grid=(10, 12)))


def test_scot_adapter_shapes_both_paradigms() -> None:
    steady = build_scot(TINY_SCOT_CFG, _io(6, 0, 4, grid=SCOT_GRID))
    prediction = steady({b.KEY_INPUTS: torch.zeros(2, 6, *SCOT_GRID)})
    assert prediction.shape == (2, 4, *SCOT_GRID)

    ar = build_scot(TINY_SCOT_CFG, _io(6, 1, 1, grid=SCOT_GRID))
    prediction = ar(_scot_ar_sample())
    assert prediction.shape == (2, 1, *SCOT_GRID)


def test_scot_ar_conditioning_reaches_the_model() -> None:
    ar = build_scot(TINY_SCOT_CFG, _io(6, 1, 1, grid=SCOT_GRID)).eval()
    sample = _scot_ar_sample(batch_size=1)
    with torch.no_grad():
        reference = ar(sample)
        perturbed = ar(sample | {b.KEY_INJECTION_FLOW: torch.ones(1, 2)})
    assert not torch.allclose(reference, perturbed)


def test_scot_rejects_indivisible_grids() -> None:
    with pytest.raises(ValueError, match="divisible by 32"):
        build_scot(TINY_SCOT_CFG, _io(6, 0, 4, grid=(48, 64)))


def test_dpot_adapter_shapes_both_paradigms() -> None:
    steady = build_dpot(TINY_DPOT_CFG, _io(6, 0, 4, grid=(8, 12)))
    prediction = steady({b.KEY_INPUTS: torch.zeros(2, 6, 8, 12)})
    assert prediction.shape == (2, 4, 8, 12)

    ar = build_dpot(TINY_DPOT_CFG, _io(6, 1, 1, grid=(8, 12)))
    prediction = ar(_ar_sample())
    assert prediction.shape == (2, 1, 8, 12)


def test_dpot_ar_conditioning_reaches_the_model() -> None:
    ar = build_dpot(TINY_DPOT_CFG, _io(6, 1, 1, grid=(8, 12))).eval()
    sample = _ar_sample(batch_size=1)
    with torch.no_grad():
        reference = ar(sample)
        perturbed = ar(sample | {b.KEY_INJECTION_FLOW: torch.ones(1, 2)})
    assert not torch.allclose(reference, perturbed)


def test_dpot_noise_is_training_gated() -> None:
    # The norm-relative injection needs a non-zero state to have any magnitude.
    ar = build_dpot(TINY_DPOT_CFG, _io(6, 1, 1, grid=(8, 12)))
    sample = _ar_sample(batch_size=1) | {b.KEY_STATE_IN: torch.ones(1, 1, 8, 12)}

    ar.train()
    with torch.no_grad():
        assert not torch.allclose(ar(sample), ar(sample))

    ar.eval()
    with torch.no_grad():
        assert torch.allclose(ar(sample), ar(sample))


def test_dpot_rejects_bad_grids_and_modes() -> None:
    with pytest.raises(ValueError, match="divisible by patch"):
        build_dpot(TINY_DPOT_CFG, _io(6, 0, 4, grid=(10, 12)))

    over_modes = OmegaConf.merge(TINY_DPOT_CFG, {"modes": 3})
    assert isinstance(over_modes, DictConfig)
    with pytest.raises(ValueError, match="ceiling"):
        build_dpot(over_modes, _io(6, 0, 4, grid=(8, 12)))


TINY_AVIT_CFG = OmegaConf.create(
    {
        "name": "avit",
        "embed_dim": 16,
        "num_heads": 2,
        "processor_blocks": 1,
        "bias_type": "rel",
        "drop_path": 0.0,
    }
)
AVIT_GRID = (32, 48)  # the hMLP stem needs axes divisible by 16


def _avit_ar_sample(batch_size: int = 2) -> dict[str, torch.Tensor]:
    inputs = torch.zeros(batch_size, 6, *AVIT_GRID)
    inputs[:, 5, 4:8, 4:8] = 1.0  # a non-zero well patch for the forcing channels
    return {
        b.KEY_INPUTS: inputs,
        b.KEY_STATE_IN: torch.randn(batch_size, 1, *AVIT_GRID),
        b.KEY_INJECTION_FLOW: torch.zeros(batch_size, 2),
        b.KEY_INJECTION_TEMPERATURE: torch.zeros(batch_size, 2),
    }


def test_avit_adapter_ar_shape() -> None:
    ar = build_avit(TINY_AVIT_CFG, _io(6, 1, 1, grid=AVIT_GRID))
    prediction = ar(_avit_ar_sample())
    assert prediction.shape == (2, 1, *AVIT_GRID)


def test_avit_conditioning_survives_the_instance_norm() -> None:
    """Check that perturbing the flow changes the prediction despite the instance norm.

    The instance norm zeroes spatially constant broadcast channels; the current-forcing
    representation carries the signal through it.
    """
    ar = build_avit(TINY_AVIT_CFG, _io(6, 1, 1, grid=AVIT_GRID)).eval()
    sample = _avit_ar_sample(batch_size=1)
    with torch.no_grad():
        reference = ar(sample)
        perturbed = ar(sample | {b.KEY_INJECTION_FLOW: torch.ones(1, 2)})
    assert not torch.allclose(reference, perturbed)


def test_avit_is_ar_only() -> None:
    cfg = OmegaConf.load(CONF_DIR / "model" / "avit.yaml")
    run_cfg = OmegaConf.load(CONF_DIR / "config.yaml")
    assert isinstance(cfg, DictConfig) and isinstance(run_cfg, DictConfig)
    with pytest.raises(ValueError, match="does not support paradigm"):
        build_model(cfg, run_cfg.budget, paradigm="steady", io=_io(6, 0, 4, grid=(320, 1280)))


def test_avit_rejects_bad_grids_and_unrepresentable_conditioning() -> None:
    with pytest.raises(ValueError, match="divisible by 16"):
        build_avit(TINY_AVIT_CFG, _io(6, 1, 1, grid=(24, 48)))

    # Series to condition on, but no well embedding to structure them spatially.
    no_well = ModelIO(6, 1, 1, grid=AVIT_GRID, static_fields=STATICS[:5] + ("other",))
    with pytest.raises(ValueError, match="well_flow_rates"):
        build_avit(TINY_AVIT_CFG, no_well)


def test_avit_runs_bare_on_unforced_datasets() -> None:
    """Check that AViT builds with no series and no well field (state history plus statics)."""
    io = ModelIO(
        1, 1, 1, grid=AVIT_GRID, static_fields=("diffusion_coefficient",), series_fields=()
    )
    model = build_avit(TINY_AVIT_CFG, io)

    batch = {
        b.KEY_STATE_IN: torch.randn(2, 1, *AVIT_GRID),
        b.KEY_INPUTS: torch.randn(2, 1, *AVIT_GRID),
    }
    assert model(batch).shape == (2, 1, *AVIT_GRID)


def test_avit_shipped_config_passes_the_budget_check() -> None:
    cfg = OmegaConf.load(CONF_DIR / "model" / "avit.yaml")
    run_cfg = OmegaConf.load(CONF_DIR / "config.yaml")
    assert isinstance(cfg, DictConfig) and isinstance(run_cfg, DictConfig)
    assert int(cfg.training.scheduler.max_epochs) == int(cfg.training.epochs)

    ar_io = _io(6, int(cfg.window.t_in), int(cfg.window.t_out), grid=(320, 1280))
    build_model(cfg, run_cfg.budget, paradigm="ar", io=ar_io)


def test_dpot_shipped_config_passes_the_budget_check() -> None:
    cfg = OmegaConf.load(CONF_DIR / "model" / "dpot.yaml")
    run_cfg = OmegaConf.load(CONF_DIR / "config.yaml")
    assert isinstance(cfg, DictConfig) and isinstance(run_cfg, DictConfig)
    assert int(cfg.training.scheduler.total_steps) == int(cfg.training.epochs)
    budget = run_cfg.budget

    # Sized at the step-1 grid; larger steps use model_step sizings
    build_model(cfg, budget, paradigm="steady", io=_io(6, 0, 4, grid=(320, 1280)))
    ar_io = _io(6, int(cfg.window.t_in), int(cfg.window.t_out), grid=(320, 1280))
    build_model(cfg, budget, paradigm="ar", io=ar_io)


def test_scot_shipped_config_passes_the_budget_check() -> None:
    cfg = OmegaConf.load(CONF_DIR / "model" / "scot.yaml")
    run_cfg = OmegaConf.load(CONF_DIR / "config.yaml")
    assert isinstance(cfg, DictConfig) and isinstance(run_cfg, DictConfig)
    assert int(cfg.training.scheduler.max_epochs) == int(cfg.training.epochs)
    budget = run_cfg.budget

    build_model(cfg, budget, paradigm="steady", io=_io(6, 0, 4, grid=(320, 1280)))
    ar_io = _io(6, int(cfg.window.t_in), int(cfg.window.t_out), grid=(320, 1280))
    build_model(cfg, budget, paradigm="ar", io=ar_io)


def test_cno_shipped_config_passes_the_budget_check() -> None:
    cfg = OmegaConf.load(CONF_DIR / "model" / "cno.yaml")
    run_cfg = OmegaConf.load(CONF_DIR / "config.yaml")
    assert isinstance(cfg, DictConfig) and isinstance(run_cfg, DictConfig)
    budget = run_cfg.budget

    build_model(cfg, budget, paradigm="steady", io=_io(6, 0, 4, grid=(320, 1280)))
    ar_io = _io(6, int(cfg.window.t_in), int(cfg.window.t_out), grid=(320, 1280))
    build_model(cfg, budget, paradigm="ar", io=ar_io)


def test_ffno_shipped_config_passes_the_budget_check() -> None:
    cfg = OmegaConf.load(CONF_DIR / "model" / "ffno.yaml")
    run_cfg = OmegaConf.load(CONF_DIR / "config.yaml")
    assert isinstance(cfg, DictConfig) and isinstance(run_cfg, DictConfig)
    assert int(cfg.training.scheduler.max_epochs) == int(cfg.training.epochs)
    budget = run_cfg.budget

    build_model(cfg, budget, paradigm="steady", io=_io(6, 0, 4, grid=(320, 1280)))
    ar_io = _io(6, int(cfg.window.t_in), int(cfg.window.t_out), grid=(320, 1280))
    build_model(cfg, budget, paradigm="ar", io=ar_io)


def test_convnext_shipped_config_passes_the_budget_check() -> None:
    """Check that the shipped ConvNeXt config builds within budget and resolves its scheduler."""
    cfg = OmegaConf.load(CONF_DIR / "model" / "convnext.yaml")
    run_cfg = OmegaConf.load(CONF_DIR / "config.yaml")
    assert isinstance(cfg, DictConfig) and isinstance(run_cfg, DictConfig)
    assert int(cfg.training.scheduler.max_epochs) == int(cfg.training.epochs)
    budget = run_cfg.budget

    build_model(cfg, budget, paradigm="steady", io=_io(6, 0, 4, grid=(320, 1280)))
    ar_io = _io(6, int(cfg.window.t_in), int(cfg.window.t_out), grid=(320, 1280))
    build_model(cfg, budget, paradigm="ar", io=ar_io)


def test_tfno_shipped_config_passes_the_budget_check() -> None:
    """Check that the shipped TFNO config builds within budget for both paradigms."""
    cfg = OmegaConf.load(CONF_DIR / "model" / "tfno.yaml")
    run_cfg = OmegaConf.load(CONF_DIR / "config.yaml")
    assert isinstance(cfg, DictConfig) and isinstance(run_cfg, DictConfig)
    budget = run_cfg.budget

    build_model(cfg, budget, paradigm="steady", io=_io(6, 0, 4, grid=(320, 1280)))
    ar_io = _io(6, int(cfg.window.t_in), int(cfg.window.t_out), grid=(320, 1280))
    build_model(cfg, budget, paradigm="ar", io=ar_io)
