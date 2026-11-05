"""Hand-computed cases for every benchmark metric, including the physical PAT thresholds."""

from __future__ import annotations

import pytest
import torch
from torch import nn

from ml import metrics as m

# (T=3, H=2, W=2) label around the 10 degC background; snapshot 3 is pure background
LABEL = torch.tensor(
    [
        [[10.0, 10.0], [12.0, 10.05]],
        [[10.0, 11.5], [12.0, 10.0]],
        [[10.0, 10.0], [10.0, 10.0]],
    ]
)


def test_perfect_prediction_is_zero_everywhere() -> None:
    result = m.evaluate(LABEL.clone(), LABEL.clone())

    assert set(result) == set(m.RESULT_KEYS)
    for key in (m.KEY_MSE, m.KEY_RMSE, m.KEY_MAE, m.KEY_MAX_ERROR, m.KEY_MAPE):
        assert result[key] == pytest.approx(0.0)
    # A negative normalized PAT threshold would make this a constant 100
    assert result[m.KEY_PAT] == pytest.approx(0.0)
    assert result[m.KEY_SHAPE_MISMATCH] == pytest.approx(0.0)
    assert result[m.KEY_MASKED_MAE] == pytest.approx(0.0)


def test_max_error_and_pat_hand_case() -> None:
    prediction = LABEL.clone()
    prediction[0, 1, 0] += 0.5  # one cell off by 0.5
    prediction[1, 0, 1] -= 0.05  # one cell off below the 0.1 threshold

    assert m.max_error(prediction, LABEL).item() == pytest.approx(0.5)
    # 1 of 12 cells exceeds 0.1 degC -> 8.333 %.
    assert m.pat(prediction, LABEL, m.PAT_LOW_THRESHOLD_C).item() == pytest.approx(100.0 / 12.0)

    with pytest.raises(ValueError, match="positive"):
        m.pat(prediction, LABEL, -0.49)  # the reference eval's effective threshold


def test_mape_matches_the_epsilon_stabilized_formula() -> None:
    label = torch.tensor([[[2.0, 4.0]]])
    prediction = torch.tensor([[[1.0, 5.0]]])
    # |1/2| and |1/4| -> mean 0.375 (a fraction, sklearn parity).
    assert m.mape_fraction(prediction, label).item() == pytest.approx(0.375)


def test_masked_mae_hand_case() -> None:
    # Label: one cell at +2 above background -> masked value 1.0 (threshold 1.0).
    label = torch.full((1, 2, 2), 10.0)
    label[0, 0, 0] = 12.0
    # Prediction: that cell at +1.5 -> masked 0.5; plus a cell at -2 -> masked -1.0.
    prediction = torch.full((1, 2, 2), 10.0)
    prediction[0, 0, 0] = 11.5
    prediction[0, 1, 1] = 8.0

    # |masked_label - masked_pred| = [0.5, 0, 0, 1.0] -> MAE 0.375; label MAE 0.25.
    assert m.masked_mae(prediction, label).item() == pytest.approx(0.375 / 0.25)


def test_masked_mae_batch_averages_per_sample_ratios() -> None:
    label = torch.full((2, 1, 2, 2), 10.0)
    label[:, 0, 0, 0] = 12.0
    prediction = label.clone()
    prediction[0, 0, 0, 0] = 11.5  # sample 0: ratio 0.5/1.0 = 0.5
    prediction[1, 0, 0, 0] = 12.0  # sample 1: perfect -> 0.0

    assert m.masked_mae(prediction, label).item() == pytest.approx(0.25)


def test_masked_mae_empty_mask_raises() -> None:
    flat = torch.full((1, 2, 2), 10.0)
    with pytest.raises(ValueError, match="empty label mask"):
        m.masked_mae(flat.clone(), flat)


def quiet_batch() -> tuple[torch.Tensor, torch.Tensor]:
    """Build a batch whose last sample clears 0.1 degC but never 1.0 degC."""
    label = torch.full((3, 4, 4, 4), m.T_INIT_C)
    label[0, :, 1:3, 1:3] = 13.0
    label[1, :, 2:4, 0:2] = 12.5
    label[2, :, 1, 1:3] = 10.5  # above the plume mask, below the relevance mask

    prediction = torch.full((3, 4, 4, 4), m.T_INIT_C)
    prediction[0, :, 1:3, 1:3] = 12.0
    prediction[1, :, 2:4, 0:2] = 12.0
    return prediction, label


def test_support_counts_identify_the_unscoreable_samples() -> None:
    _, label = quiet_batch()

    support = m.heat_pumps_support(label)
    assert support[m.KEY_MASKED_MAE] == 2  # the quiet sample has no relevance mask
    assert support[m.KEY_SHAPE_MISMATCH] == 3  # but it does have a plume mask
    for key in (m.KEY_MSE, m.KEY_MAE, m.KEY_PAT, m.KEY_MAX_ERROR, m.KEY_MAPE):
        assert support[key] == 3


def test_evaluate_skips_unscoreable_samples_instead_of_raising() -> None:
    """Check that a quiet trajectory is excluded from MaskedMAE only and every key returns."""
    prediction, label = quiet_batch()

    result = m.evaluate(prediction, label)

    assert set(result) == set(m.RESULT_KEYS)
    # MaskedMAE equals the two supported samples' value; full-support keys see all three
    supported = m.evaluate(prediction[:2], label[:2])
    assert result[m.KEY_MASKED_MAE] == pytest.approx(supported[m.KEY_MASKED_MAE])
    assert result[m.KEY_MAE] != pytest.approx(supported[m.KEY_MAE])


def test_masked_mae_skip_policy_is_opt_in() -> None:
    prediction, label = quiet_batch()

    # The default policy raises when any sample has an empty mask.
    with pytest.raises(ValueError, match="at least one sample"):
        m.masked_mae(prediction, label)

    skipped = m.masked_mae(prediction, label, on_empty="skip")
    assert skipped.item() == pytest.approx(m.masked_mae(prediction[:2], label[:2]).item())

    # A batch with nothing to average over still raises under either policy.
    flat = torch.full((2, 3, 2, 2), m.T_INIT_C)
    with pytest.raises(ValueError, match="every sample"):
        m.masked_mae(flat.clone(), flat, on_empty="skip")


def test_shape_mismatch_hand_case() -> None:
    # Label plume (union over time): 3 cells; prediction misses one, adds one -> 2/3
    label = torch.full((3, 2, 2), 10.0)
    label[0, 0, 0] = 11.0
    label[0, 1, 0] = 11.0
    label[1, 0, 1] = 11.0  # only in the second timestep — the union must catch it
    prediction = torch.full((3, 2, 2), 10.0)
    prediction[0, 0, 0] = 11.0
    prediction[0, 1, 0] = 11.0
    prediction[1, 1, 1] = 11.0  # extra cell instead of (0, 1)

    assert m.shape_mismatch(prediction, label).item() == pytest.approx(2.0 / 3.0)

    with pytest.raises(ValueError, match="empty label plume"):
        m.shape_mismatch(prediction, torch.full((3, 2, 2), 10.0))


def test_shape_mismatch_refuses_a_time_axis_shorter_than_the_reference_allows() -> None:
    """Check that a two-snapshot window raises, as the reference's ``label.shape[-3] >= 3``."""
    short = torch.full((2, 2, 2), 10.0)
    short[0, 0, 0] = 11.0

    with pytest.raises(ValueError, match="at least 3 snapshots"):
        m.shape_mismatch(short.clone(), short)

    batched = short.unsqueeze(0)
    with pytest.raises(ValueError, match="at least 3 snapshots"):
        m.shape_mismatch(batched.clone(), batched)


def test_ratio_metrics_are_scale_invariant_under_correct_thresholds() -> None:
    torch.manual_seed(0)
    label = 10.0 + torch.randn(3, 4, 6, 5)
    prediction = label + 0.3 * torch.randn_like(label)

    def normed(x: torch.Tensor) -> torch.Tensor:
        return (x - 5.0) / 10.0

    physical = m.masked_mae(prediction, label, threshold=1.0, t_init=10.0)
    scaled = m.masked_mae(normed(prediction), normed(label), threshold=0.1, t_init=0.5)
    assert physical.item() == pytest.approx(scaled.item(), rel=1e-5)

    physical = m.shape_mismatch(prediction, label, threshold=0.1, t_init=10.0)
    scaled = m.shape_mismatch(normed(prediction), normed(label), threshold=0.01, t_init=0.5)
    assert physical.item() == pytest.approx(scaled.item(), rel=1e-6)


def test_evaluate_classical_metrics_use_the_official_scaling() -> None:
    prediction = LABEL.clone()
    prediction += 1.0  # constant +1 degC error -> 0.1 on the 5-15 scaling

    result = m.evaluate(prediction, LABEL)
    assert result[m.KEY_MAE] == pytest.approx(0.1, rel=1e-6)
    assert result[m.KEY_MSE] == pytest.approx(0.01, rel=1e-5)
    assert result[m.KEY_RMSE] == pytest.approx(0.1, rel=1e-5)
    assert result[m.KEY_PAT] == pytest.approx(100.0)  # every cell is off by 1 degC


def test_parameter_counting() -> None:
    model = nn.Linear(3, 2)  # 3*2 weights + 2 biases = 8 float32 params
    assert m.count_parameters(model) == 8
    assert m.model_size_mb(model) == pytest.approx(8 * 4 / (1024 * 1024))

    model.bias.requires_grad = False
    assert m.count_parameters(model) == 6


# PDE-surrogate metric set _______


def test_nrmse_hand_case() -> None:
    # Label RMS sqrt((9+16+0+0)/4) = 2.5, error RMS 1 -> nRMSE 0.4
    label = torch.tensor([[[3.0, 4.0], [0.0, 0.0]]])
    prediction = label + 1.0
    assert m.nrmse(prediction, label).item() == pytest.approx(0.4)


def test_nrmse_averages_per_snapshot_then_per_sample() -> None:
    """Check that nRMSE averages per-snapshot ratios, then per-sample values."""
    label = torch.tensor([[[2.0, 2.0], [2.0, 2.0]], [[10.0, 10.0], [10.0, 10.0]]])
    prediction = label.clone()
    prediction[0] += 1.0  # ratio 0.5
    prediction[1] += 1.0  # ratio 0.1
    assert m.nrmse(prediction, label).item() == pytest.approx(0.3)

    # Batched input averages the per-sample values.
    batch_label = torch.stack([label, label])
    batch_prediction = torch.stack([prediction, label.clone()])
    assert m.nrmse(batch_prediction, batch_label).item() == pytest.approx(0.15)


def test_nrmse_is_scale_invariant() -> None:
    label = torch.tensor([[[1.0, 2.0], [3.0, 4.0]]])
    prediction = torch.tensor([[[1.1, 1.9], [3.3, 3.6]]])
    assert m.nrmse(prediction, label).item() == pytest.approx(
        m.nrmse(prediction * 7.0, label * 7.0).item(), rel=1e-6
    )


def test_nrmse_rejects_degenerate_input() -> None:
    zeros = torch.zeros(1, 2, 2)
    with pytest.raises(ValueError, match="all-zero label snapshot"):
        m.nrmse(zeros.clone(), zeros)
    with pytest.raises(ValueError, match="expects"):
        m.nrmse(torch.zeros(2), torch.zeros(2))


def test_pdebench_set_reports_raw_units_and_no_plume_metrics() -> None:
    # Water-depth-like values: the plume metrics would be meaningless here.
    label = torch.tensor([[[1.0, 2.0], [3.0, 4.0]], [[1.0, 1.0], [1.0, 1.0]]])
    prediction = label + 0.5

    result = m.evaluate_pdebench(prediction, label)
    assert set(result) == set(m.RESULT_KEYS_PDEBENCH)
    # No background temperature here, so none of the plume keys are computable.
    for key in m.PLUME_KEYS:
        assert key not in result
    # The "(unnormed)" keys are the data's own units, whatever the key string says.
    assert result[m.KEY_MAE_C] == pytest.approx(0.5)
    assert result[m.KEY_MSE_C] == pytest.approx(0.25)
    assert result[m.KEY_MAX_ERROR_C] == pytest.approx(0.5)
    assert result[m.KEY_NRMSE] > 0.0


def test_metric_set_lookup() -> None:
    heat_pumps = m.metric_set(m.HEAT_PUMPS_METRICS)
    assert heat_pumps.keys == m.RESULT_KEYS
    assert heat_pumps.monitor_key == m.KEY_MAE  # rollout MAE selects checkpoints

    pdebench = m.metric_set(m.PDEBENCH_METRICS)
    assert pdebench.keys == m.RESULT_KEYS_PDEBENCH
    assert pdebench.monitor_key == m.KEY_NRMSE

    with pytest.raises(KeyError, match="unknown metric set"):
        m.metric_set("pde_bench")


# Pinned values on a fixed field _______

# Reference-evaluation values on `pin_fixture`
PIN_EXPECTED = {
    m.KEY_MSE: 0.00194033203125,
    m.KEY_RMSE: 0.044049200120433514,
    m.KEY_MAE: 0.016835937500000002,
    m.KEY_MAX_ERROR: 0.15999999999999992,
    m.KEY_MAPE: 0.025283804928221288,
    m.KEY_PAT: 17.1875,
    m.KEY_SHAPE_MISMATCH: 0.3169642984867096,
    m.KEY_MASKED_MAE: 0.8289473684210527,
}

# Integer-by-integer division promotes to float32 even from float64 inputs
PIN_FLOAT32_KEYS = (m.KEY_PAT, m.KEY_SHAPE_MISMATCH)


def pin_fixture() -> tuple[torch.Tensor, torch.Tensor]:
    """Build a deterministic two-sample field exercising both masks and both error modes."""
    label = torch.full((2, 4, 8, 8), m.T_INIT_C, dtype=torch.float64)

    # Sample 0: a hot core well above the 1.0 degC mask, growing over time.
    for t in range(4):
        label[0, t, 2 : 4 + t, 2:5] = 12.0 + 0.5 * t

    # Sample 0: a faint fringe that clears 0.1 degC but never 1.0 degC
    label[0, :, 6, 1:4] = 10.4

    # Sample 1: a cooler, displaced plume plus a cold anomaly below background
    label[1, :, 5:7, 3:6] = 11.5
    label[1, :, 1, 6] = 8.25

    prediction = torch.full((2, 4, 8, 8), m.T_INIT_C, dtype=torch.float64)

    # Sample 0: right place, too weak — the amplitude error mode.
    for t in range(4):
        prediction[0, t, 2 : 4 + t, 2:5] = 11.25 + 0.25 * t

    # Sample 1: displaced by one cell, fringe missed — the placement error mode.
    prediction[1, :, 5:7, 4:7] = 11.0
    prediction[1, :, 1, 6] = 9.0

    return prediction, label


def test_evaluate_pins_all_keys_on_a_fixed_field() -> None:
    prediction, label = pin_fixture()

    result = m.evaluate(prediction, label)

    assert set(result) == set(m.RESULT_KEYS)
    for key, expected in PIN_EXPECTED.items():
        tolerance = 1e-6 if key in PIN_FLOAT32_KEYS else 1e-12
        assert result[key] == pytest.approx(expected, rel=tolerance), key


def test_pin_fixture_supports_both_masks_on_every_sample() -> None:
    """Check that every pin_fixture sample has non-empty MaskedMAE and shape masks."""
    _, label = pin_fixture()
    deviation = torch.abs(label - m.T_INIT_C)

    assert (deviation > m.MASKED_MAE_THRESHOLD_C).flatten(1).any(dim=1).all()
    assert (deviation > m.SHAPE_THRESHOLD_C).flatten(1).any(dim=1).all()


def test_the_reporting_scale_drives_only_the_normed_keys() -> None:
    """Check that the reporting scale changes only the "(normed)" keys."""
    prediction = LABEL.clone()
    prediction[0, 1, 0] += 0.5

    nominal = m.evaluate(prediction, LABEL, m.OFFICIAL_TEMPERATURE_SCALE)
    official = m.evaluate(prediction, LABEL, m.ReportingScale(5.65, 14.99))

    # MAE is affine in the scale: narrowing the range by its ratio inflates it.
    ratio = (15.0 - 5.0) / (14.99 - 5.65)
    assert official[m.KEY_MAE] == pytest.approx(nominal[m.KEY_MAE] * ratio)
    assert official[m.KEY_MSE] == pytest.approx(nominal[m.KEY_MSE] * ratio**2)

    # Everything computed on physical values is untouched by the choice.
    for key in (m.KEY_MAE_C, m.KEY_MSE_C, m.KEY_MAX_ERROR_C, m.KEY_PAT, m.KEY_PAT_HIGH):
        assert official[key] == pytest.approx(nominal[key]), key
    assert official[m.KEY_SHAPE_MISMATCH] == pytest.approx(nominal[m.KEY_SHAPE_MISMATCH])
    assert official[m.KEY_MASKED_MAE] == pytest.approx(nominal[m.KEY_MASKED_MAE])


def test_a_degenerate_reporting_scale_is_refused() -> None:
    with pytest.raises(ValueError, match="degenerate reporting scale"):
        m.ReportingScale(10.0, 10.0)


def test_the_official_key_set_is_the_reference_thirteen() -> None:
    """Check that the key strings are verbatim those of the reference's ``eval_metrics``."""
    assert set(m.RESULT_KEYS) == {
        "MSE (normed) [-]",
        "MSE (unnormed) [degC^2]",
        "RMSE (normed) [-]",
        "RMSE (unnormed) [degC]",
        "MAE (normed) [-]",
        "MAE (unnormed) [degC]",
        "Max Error (normed) [-]",
        "Max Error (unnormed) [degC]",
        "MAPE (normed) [%]",
        "PAT 0.1degC (unnormed) [%]",
        "PAT 1.0degC (unnormed) [%]",
        "MaskedMAE (unnormed) [degC]",
        "Shape mismatch (unnormed) [-]",
    }
    assert set(m.evaluate(LABEL.clone(), LABEL.clone())) == set(m.RESULT_KEYS)


def test_both_pat_thresholds_are_reported() -> None:
    prediction = LABEL.clone()
    prediction[0, 1, 0] += 0.5  # over 0.1 degC, under 1.0 degC
    prediction[1, 1, 0] += 2.0  # over both

    result = m.evaluate(prediction, LABEL)
    assert result[m.KEY_PAT] == pytest.approx(200.0 / 12.0)  # 2 of 12 cells
    assert result[m.KEY_PAT_HIGH] == pytest.approx(100.0 / 12.0)  # 1 of 12 cells
