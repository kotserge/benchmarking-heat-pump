"""Config-driven policy builders and the metric accumulator's parity."""

from __future__ import annotations

import numpy as np
import pytest
import torch
from omegaconf import OmegaConf
from torch import nn

from ml import metrics
from ml.data.stepfile import StepFile
from ml.training._base import MetricAccumulator, build_loss, build_optimizer, build_scheduler
from ml.training.setup import reporting_scale


def test_policy_builders_from_config() -> None:
    params = list(nn.Linear(3, 2).parameters())

    adam = build_optimizer(params, OmegaConf.create({"name": "adam", "lr": 1e-3}))
    assert isinstance(adam, torch.optim.Adam)
    assert adam.defaults["lr"] == pytest.approx(1e-3)

    sgd = build_optimizer(params, OmegaConf.create({"name": "sgd", "lr": 0.1, "momentum": 0.9}))
    assert sgd.defaults["momentum"] == pytest.approx(0.9)

    scheduler = build_scheduler(adam, OmegaConf.create({"name": "step", "step_size": 10}))
    assert isinstance(scheduler, torch.optim.lr_scheduler.StepLR)

    assert isinstance(build_loss("mse"), nn.MSELoss)
    assert isinstance(build_loss("l1"), nn.L1Loss)


def test_policy_builders_reject_unknown_names() -> None:
    params = list(nn.Linear(3, 2).parameters())
    with pytest.raises(KeyError, match="unknown optimizer"):
        build_optimizer(params, OmegaConf.create({"name": "adamax"}))
    with pytest.raises(KeyError, match="unknown scheduler"):
        build_scheduler(
            build_optimizer(params, OmegaConf.create({"name": "adam", "lr": 1e-3})),
            OmegaConf.create({"name": "cyclic"}),
        )
    with pytest.raises(KeyError, match="unknown loss"):
        build_loss("huber")


def test_metric_accumulator_matches_one_shot_evaluate() -> None:
    # Uneven batch sizes are the case that breaks naive averaging.
    torch.manual_seed(0)
    labels = 10.0 + torch.randn(10, 4, 6, 5)
    predictions = labels + 0.3 * torch.randn_like(labels)

    accumulator = MetricAccumulator()
    for chunk in ([0, 3], [3, 6], [6, 10]):
        accumulator.update(predictions[chunk[0] : chunk[1]], labels[chunk[0] : chunk[1]])
    accumulated = accumulator.compute()

    one_shot = metrics.evaluate(predictions, labels)
    for key in metrics.RESULT_KEYS:
        assert accumulated[key] == pytest.approx(one_shot[key], rel=1e-5), key


def test_metric_accumulator_matches_one_shot_for_the_pdebench_set() -> None:
    """Check that chunked accumulation matches one-shot evaluation for the PDEBench set."""
    torch.manual_seed(1)
    labels = 1.0 + torch.rand(10, 4, 6, 5)
    predictions = labels + 0.1 * torch.randn_like(labels)

    accumulator = MetricAccumulator(metrics.PDEBENCH_METRICS)
    for chunk in ([0, 3], [3, 6], [6, 10]):
        accumulator.update(predictions[chunk[0] : chunk[1]], labels[chunk[0] : chunk[1]])
    accumulated = accumulator.compute()

    one_shot = metrics.evaluate_pdebench(predictions, labels)
    for key in metrics.RESULT_KEYS_PDEBENCH:
        assert accumulated[key] == pytest.approx(one_shot[key], rel=1e-5), key
    assert accumulator.monitor_key == metrics.KEY_NRMSE


def test_metric_accumulator_resets_and_rejects_empty_compute() -> None:
    accumulator = MetricAccumulator()
    with pytest.raises(ValueError, match="no batches"):
        accumulator.compute()

    # Deviations must exceed the 1 degC mask threshold or evaluate() raises.
    labels = 10.0 + 2.0 * torch.rand(2, 4, 3, 3)
    accumulator.update(labels, labels)
    accumulator.reset()
    with pytest.raises(ValueError, match="no batches"):
        accumulator.compute()


def test_optimizer_no_decay_grouping_splits_norm_and_bias() -> None:
    """Check that only multi-dim non-bias weights land in the weight-decaying group."""
    module = nn.Sequential(nn.Linear(3, 4), nn.LayerNorm(4))
    cfg = OmegaConf.create(
        {"name": "adamw", "lr": 1e-3, "weight_decay": 0.5, "no_decay_norm_bias": True}
    )
    optimizer = build_optimizer(module, cfg)

    assert [group["weight_decay"] for group in optimizer.param_groups] == [0.0, 0.5]
    assert len(optimizer.param_groups[1]["params"]) == 1  # the Linear weight
    assert len(optimizer.param_groups[0]["params"]) == 3  # its bias + LayerNorm w/b

    with pytest.raises(TypeError, match="needs the module"):
        build_optimizer(list(module.parameters()), cfg)


def test_dadapt_adan_builds_and_steps() -> None:
    module = nn.Linear(2, 1)
    cfg = OmegaConf.create(
        {
            "name": "dadapt_adan",
            "lr": 1.0,
            "growth_rate": 1.05,
            "weight_decay": 1.0e-3,
            "no_decay_norm_bias": True,
        }
    )
    optimizer = build_optimizer(module, cfg)
    module(torch.randn(4, 2)).pow(2).mean().backward()
    optimizer.step()  # one D-Adaptation step must run without a fixed lr


def test_multi_device_requires_an_initialized_process_group(make_step_file) -> None:
    """Check that world size above 1 without a process group raises, and a single device passes."""
    from ml.data.stepfile import StepFile
    from ml.training.steady import SteadyModule

    path, _ = make_step_file(with_state=True)
    module = SteadyModule(
        nn.Linear(1, 1),
        OmegaConf.create({"optimizer": {"name": "adam", "lr": 1e-3}, "loss": "mse"}),
        normalizer=StepFile(path).normalizer(),
    )

    class _FakeTrainer:
        world_size = 2

    module.trainer = _FakeTrainer()  # type: ignore[assignment]
    with pytest.raises(RuntimeError, match="without an initialized process group"):
        module.on_fit_start()

    _FakeTrainer.world_size = 1
    module.on_fit_start()  # single-device passes


def test_metric_accumulator_reduce_is_a_noop_off_distributed() -> None:
    """Check that ``reduce()`` off-distributed leaves totals untouched, even when called twice."""
    torch.manual_seed(0)
    labels = 10.0 + torch.randn(4, 4, 3, 3)
    predictions = labels + 0.2

    accumulator = MetricAccumulator()
    accumulator.update(predictions, labels)
    before = accumulator.compute()

    accumulator.reduce()
    accumulator.reduce()  # idempotent within the epoch
    for key, value in accumulator.compute().items():
        assert value == pytest.approx(before[key]), key

    accumulator.reset()
    assert not accumulator.has_data


def test_gradient_clipping_carries_its_algorithm() -> None:
    """Check that ``gradient_clipping`` returns the clip algorithm alongside the value."""
    from ml.training.train import gradient_clipping

    assert gradient_clipping(OmegaConf.create({"loss": "mse"})) == (None, None)

    by_norm = OmegaConf.create({"gradient_clip": {"value": 5.0, "algorithm": "norm"}})
    assert gradient_clipping(by_norm) == (5.0, "norm")

    by_value = OmegaConf.create({"gradient_clip": {"value": 0.1, "algorithm": "value"}})
    assert gradient_clipping(by_value) == (0.1, "value")

    unknown = OmegaConf.create({"gradient_clip": {"value": 1.0, "algorithm": "l2"}})
    with pytest.raises(ValueError, match="unknown gradient_clip.algorithm"):
        gradient_clipping(unknown)


def test_accumulator_weights_each_key_by_what_it_actually_scored() -> None:
    """Check that a quiet trajectory is excluded from MaskedMAE only, whatever the batching."""
    from test_metrics import quiet_batch

    prediction, label = quiet_batch()

    whole = MetricAccumulator()
    whole.update(prediction, label)

    split = MetricAccumulator()
    split.update(prediction[:1], label[:1])
    split.update(prediction[1:], label[1:])

    for key in metrics.RESULT_KEYS:
        assert whole.compute()[key] == pytest.approx(split.compute()[key], rel=1e-5), key

    # The exclusion is recorded, and only for the affected key.
    assert whole.excluded_counts == {metrics.KEY_MASKED_MAE: 1}
    assert split.excluded_counts == {metrics.KEY_MASKED_MAE: 1}

    # MaskedMAE equals the value over the supported samples alone.
    supported = MetricAccumulator()
    supported.update(prediction[:2], label[:2])
    assert whole.compute()[metrics.KEY_MASKED_MAE] == pytest.approx(
        supported.compute()[metrics.KEY_MASKED_MAE], rel=1e-5
    )


def test_pooled_diagnostic_is_not_dominated_by_a_tiny_denominator() -> None:
    """Check that pooled MaskedMAE weights by plume size; the official key averages ratios."""
    label = torch.full((2, 4, 8, 8), metrics.T_INIT_C)
    label[0, :, 1:6, 1:6] = 14.0  # a large plume
    label[1, :, 0, 0] = 11.5  # a single-cell one

    prediction = torch.full((2, 4, 8, 8), metrics.T_INIT_C)
    prediction[0, :, 1:6, 1:6] = 13.5  # the large plume is nearly right
    prediction[1, :, 4, 4] = 20.0  # the small one is badly wrong, in the wrong place

    accumulator = MetricAccumulator()
    accumulator.update(prediction, label)

    per_sample = accumulator.compute()[metrics.KEY_MASKED_MAE]
    pooled = accumulator.pooled_values[metrics.pooled_key(metrics.KEY_MASKED_MAE)]

    # The bad small-plume sample drags the per-sample mean far above the pooled value.
    assert per_sample > 3 * pooled

    # Diagnostics stay out of the official key set, which downstream reads exactly.
    assert set(accumulator.compute()) == set(metrics.RESULT_KEYS)


def test_pooled_diagnostic_covers_the_same_samples_as_the_key(make_step_file) -> None:
    """Check that the pooled diagnostic leaves out the same unsupported samples as its key."""
    from test_metrics import quiet_batch

    prediction, label = quiet_batch()

    everything = MetricAccumulator()
    everything.update(prediction, label)

    supported_only = MetricAccumulator()
    supported_only.update(prediction[:2], label[:2])

    key = metrics.pooled_key(metrics.KEY_MASKED_MAE)
    assert everything.pooled_values[key] == pytest.approx(supported_only.pooled_values[key])


def test_noop_prediction_scores_exactly_one_through_denormalization(make_step_file) -> None:
    """Check that a uniform-background prediction scores exactly 1.0 after denormalization.

    Both ratio keys divide the label's own plume by itself, so a no-op prediction scores
    1.0 on any data only if normalized outputs are denormalized exactly once.
    """
    from ml.data.stepfile import StepFile
    from ml.training.steady import SteadyModule

    path, _ = make_step_file(with_state=True)
    normalizer = StepFile(path).normalizer()
    module = SteadyModule(
        nn.Linear(1, 1),
        OmegaConf.create({"optimizer": {"name": "adam", "lr": 1e-3}, "loss": "mse"}),
        normalizer=normalizer,
    )

    # A physical target with a plume clearing both masks, and the no-op prediction.
    target_c = np.full((2, 4, 6, 5), metrics.T_INIT_C, dtype=np.float32)
    target_c[:, :, 1:3, 1:4] = 13.5
    prediction_c = np.full_like(target_c, metrics.T_INIT_C)

    # Hand them over in *normalized* space, as a model would emit them.
    module.accumulate_val_metrics(
        torch.from_numpy(normalizer.apply("temperature", prediction_c)),
        torch.from_numpy(normalizer.apply("temperature", target_c)),
    )
    scored = module._val_metrics.compute()  # pyright: ignore[reportPrivateUsage]

    assert scored[metrics.KEY_SHAPE_MISMATCH] == pytest.approx(1.0, rel=1e-6)
    assert scored[metrics.KEY_MASKED_MAE] == pytest.approx(1.0, rel=1e-6)
    # No-op PAT is the perturbed-cell fraction: 2 x 4 x 2 x 3 = 48 of 240 -> 20 %
    assert scored[metrics.KEY_PAT] == pytest.approx(20.0, rel=1e-6)


def test_pat_accumulates_as_integer_counts_not_averaged_percentages() -> None:
    """Check that chunked PAT equals one-shot PAT exactly (summed counts, one division)."""
    torch.manual_seed(3)
    labels = 10.0 + 2.0 * torch.rand(7, 4, 5, 3)
    predictions = labels + 0.3 * torch.randn_like(labels)

    accumulator = MetricAccumulator()
    for chunk in ([0, 1], [1, 5], [5, 7]):  # deliberately uneven batches
        accumulator.update(predictions[chunk[0] : chunk[1]], labels[chunk[0] : chunk[1]])
    accumulated = accumulator.compute()

    one_shot = metrics.evaluate(predictions, labels)
    assert accumulated[metrics.KEY_PAT] == one_shot[metrics.KEY_PAT]
    assert accumulated[metrics.KEY_PAT_HIGH] == one_shot[metrics.KEY_PAT_HIGH]


def test_the_accumulator_carries_the_reporting_scale_into_every_key() -> None:
    """Check that a constructor-supplied reporting scale matches one-shot evaluation on it."""
    torch.manual_seed(4)
    labels = 10.0 + 2.0 * torch.rand(4, 4, 3, 3)
    predictions = labels + 0.2 * torch.randn_like(labels)
    scale = metrics.ReportingScale(5.65, 14.99)

    accumulator = MetricAccumulator(metrics.HEAT_PUMPS_METRICS, scale)
    accumulator.update(predictions[:2], labels[:2])
    accumulator.update(predictions[2:], labels[2:])

    one_shot = metrics.evaluate(predictions, labels, scale)
    for key in metrics.RESULT_KEYS:
        assert accumulator.compute()[key] == pytest.approx(one_shot[key], rel=1e-5), key


def test_the_reporting_scale_comes_from_the_step_file(make_step_file) -> None:
    """Check that the reporting scale is the file's label min/max and a stat-less field raises."""
    train_file, _ = make_step_file(with_state=True)
    stepfile = StepFile(train_file)
    stats = stepfile.stats["temperature"]
    assert stats.min is not None and stats.max is not None

    scale = reporting_scale(stepfile, "temperature")
    assert (scale.min, scale.max) == (float(stats.min), float(stats.max))

    with pytest.raises(ValueError, match="no min/max stats"):
        reporting_scale(stepfile, "not_a_field")
