"""The steady-state (field-to-field) paradigm view, matching the official LG-CNN setup.

One sample per trajectory: normalized static inputs -> the temperature at the target
snapshots stacked as channels (default: the final annual cycle, i.e. the last four,
as the official baseline's ``labels[-4:]``), plus the shared injection conditioning
for adapters that use it (the official baseline ignores it).

The input side is selected by :data:`INPUT_SOURCES`: ``statics`` uses the file's
coefficient fields (heat-pump files); ``initial_state`` uses the trajectory's own
t = 0 state frame as the single input channel (initial-value problems without
coefficient fields).
"""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path
from typing import Literal

import numpy as np
import torch
from lightning.pytorch import LightningDataModule
from torch.utils.data import DataLoader, Dataset

from ml.data import batch as b
from ml.data.split import trajectory_split
from ml.data.stepfile import Normalizer, StepFile, Strategy, static_inputs

# Constants _______

# Default target window: the evaluated final annual cycle
DEFAULT_TARGET_SNAPSHOTS = 4

# Steady input: per-trajectory coefficient fields, or the trajectory's own t = 0 state frame
type InputSource = Literal["statics", "initial_state"]
INPUT_SOURCES: tuple[InputSource, ...] = ("statics", "initial_state")

# The seeded frame is the trajectory's first stored snapshot
SEED_SNAPSHOT = 0


# Input sources _______


def input_fields(stepfile: StepFile, input_source: InputSource) -> tuple[str, ...]:
    """Return the fields behind the steady view's input channels, in emitted order.

    Used by the dataset and by the run's tensor interface
    (:func:`ml.training.setup.model_io`); adapters may address channels by these
    names. Under ``initial_state`` the single name is the file's state field.

    Raises
    ------
    ValueError
        On an unknown source, or on ``initial_state`` over a file with no state
        field (an inputs-only split).
    """
    if input_source == "statics":
        return tuple(stepfile.static_input_fields)

    if input_source == "initial_state":
        if not stepfile.state_fields:
            raise ValueError(
                f"{stepfile.dataset_name}: input_source='initial_state' needs a state "
                "field to seed the t = 0 input frame from"
            )
        return (stepfile.state_fields[0],)

    raise ValueError(f"unsupported steady input source: {input_source!r} (known: {INPUT_SOURCES})")


# Dataset _______


class SteadyStateDataset(Dataset[b.Batch]):
    """Field-to-field samples over one step file, restricted to given trajectories.

    Raises
    ------
    ValueError
        If ``target_snapshots`` is outside ``(0, n_steps]``, the file has more than
        one state field, ``input_source`` is invalid for the file (see
        :func:`input_fields`), ``initial_state`` is combined with static input
        fields, or ``initial_state`` is combined with a target window that covers
        snapshot 0.
    """

    def __init__(
        self,
        stepfile: StepFile,
        trajectories: Sequence[int] | np.ndarray,
        *,
        normalizer: Normalizer,
        target_snapshots: int = DEFAULT_TARGET_SNAPSHOTS,
        input_source: InputSource = "statics",
    ) -> None:
        # Validate the target window and the state-field count
        n_steps = stepfile.snapshot_days.shape[0]
        if not 0 < target_snapshots <= n_steps:
            raise ValueError(f"target_snapshots must be in (0, {n_steps}], got {target_snapshots}")
        if len(stepfile.state_fields) > 1:
            raise ValueError(f"expected at most one state field, got {stepfile.state_fields}")

        # Validate the source and resolve the input channel names
        fields = input_fields(stepfile, input_source)

        # Reject `initial_state` on a file that carries static input fields
        if input_source == "initial_state" and stepfile.static_input_fields:
            raise ValueError(
                f"input_source='initial_state' on a file with static input fields "
                f"{stepfile.static_input_fields}: pick one input contract"
            )

        # The target is the trailing window; reject one that includes the seeded frame
        if input_source == "initial_state" and target_snapshots >= n_steps:
            raise ValueError(
                f"input_source='initial_state' with target_snapshots {target_snapshots} "
                f"of {n_steps}: the seeded t = 0 frame would be part of the target"
            )

        # Store the file, trajectories and resolved window
        self._file = stepfile
        self._trajectories = np.asarray(trajectories, dtype=np.int64)
        self._normalizer = normalizer
        self._window = slice(n_steps - target_snapshots, n_steps)
        self._input_source: InputSource = input_source
        self._input_fields = fields

    def __len__(self) -> int:
        """Return the number of trajectories (one sample each)."""
        return len(self._trajectories)

    def _inputs(self, trajectory: int) -> np.ndarray:
        """Return the sample's ``(C, nx, ny)`` input channels under the configured source.

        Raises
        ------
        ValueError
            On a source outside :data:`INPUT_SOURCES` (the constructor already
            rejects those).
        """
        sf, norm = self._file, self._normalizer

        if self._input_source == "statics":
            return static_inputs(sf, norm, trajectory)

        if self._input_source == "initial_state":
            # Normalize the seeded frame with the state field's own statistics, as the AR view does
            state = self._input_fields[0]
            frame = sf.read(state, trajectory, SEED_SNAPSHOT)
            return norm.apply(state, frame)[np.newaxis]

        raise ValueError(
            f"unsupported steady input source: {self._input_source!r} (known: {INPUT_SOURCES})"
        )

    def __getitem__(self, index: int) -> b.Batch:
        """Return the ``index``-th sample (see :mod:`ml.data.batch` for its keys)."""
        sf = self._file
        trajectory = int(self._trajectories[index])
        norm = self._normalizer

        # Input channels: the file's statics, or the re-roled t = 0 state frame
        inputs = self._inputs(trajectory)

        sample: b.Batch = {
            b.KEY_INPUTS: torch.from_numpy(np.ascontiguousarray(inputs)),
            b.KEY_SNAPSHOT_DAYS: torch.from_numpy(
                sf.snapshot_days[self._window].astype(np.float32)
            ),
            b.KEY_TRAJECTORY: torch.tensor(trajectory, dtype=torch.int64),
        }

        # Shared conditioning at the target snapshots, by canonical name, for series the file has
        for field_name, key in b.SERIES_KEYS.items():
            if field_name not in sf.series_fields:
                continue
            values = sf.series(field_name)[self._window]
            sample[key] = torch.from_numpy(norm.apply(field_name, values))

        # The temperature target exists only on labeled (train) files
        if sf.state_fields:
            state = sf.state_fields[0]
            target = sf.read(state, trajectory)[self._window]
            sample[b.KEY_TARGET] = torch.from_numpy(norm.apply(state, target))
        return sample


# DataModule _______


class SteadyStateDataModule(LightningDataModule):
    """Train/val from the labeled file via the seeded split; predict from the test file.

    ``split_seed`` draws the validation split and is fixed per campaign, so every
    run seed trains against the same split. ``seed`` seeds the training shuffle
    (model init is seeded by the run).

    Raises
    ------
    ValueError
        If neither ``train_file`` nor ``test_file`` is given.
    """

    def __init__(
        self,
        train_file: str | Path | None,
        test_file: str | Path | None = None,
        *,
        seed: int,
        split_seed: int,
        val_fraction: float = 0.2,
        batch_size: int = 4,
        num_workers: int = 0,
        normalization: Strategy = "minmax",
        target_snapshots: int = DEFAULT_TARGET_SNAPSHOTS,
        input_source: InputSource = "statics",
    ) -> None:
        super().__init__()
        if train_file is None and test_file is None:
            raise ValueError("need at least one of train_file / test_file")
        self._train_file = None if train_file is None else Path(train_file)
        self._test_file = None if test_file is None else Path(test_file)
        self._seed = seed
        self._split_seed = split_seed
        self._val_fraction = val_fraction
        self._batch_size = batch_size
        self._num_workers = num_workers
        self._strategy: Strategy = normalization
        self._target_snapshots = target_snapshots
        self._input_source: InputSource = input_source

        self.normalizer: Normalizer | None = None
        self._train_set: SteadyStateDataset | None = None
        self._val_set: SteadyStateDataset | None = None
        self._predict_set: SteadyStateDataset | None = None

    def setup(self, stage: str | None = None) -> None:
        """Build the train/val sets from the train file and the predict set from the test file.

        The normalizer comes from the train file, or from the test file when there
        is no train file. ``stage`` is ignored; each set is built once.
        """
        # Train/val sets and the normalizer from the train file
        if self._train_file is not None and self._train_set is None:
            sf = StepFile(self._train_file)
            self.normalizer = sf.normalizer(self._strategy)
            train_idx, val_idx = trajectory_split(
                sf.n_trajectories, seed=self._split_seed, val_fraction=self._val_fraction
            )
            self._train_set = SteadyStateDataset(
                sf,
                train_idx,
                normalizer=self.normalizer,
                target_snapshots=self._target_snapshots,
                input_source=self._input_source,
            )
            self._val_set = SteadyStateDataset(
                sf,
                val_idx,
                normalizer=self.normalizer,
                target_snapshots=self._target_snapshots,
                input_source=self._input_source,
            )

        # Predict set from the test file, whose stats are the step's global ones
        if self._test_file is not None and self._predict_set is None:
            sf = StepFile(self._test_file)
            if self.normalizer is None:
                self.normalizer = sf.normalizer(self._strategy)
            self._predict_set = SteadyStateDataset(
                sf,
                np.arange(sf.n_trajectories),
                normalizer=self.normalizer,
                target_snapshots=self._target_snapshots,
                input_source=self._input_source,
            )

    def _loader(self, dataset: SteadyStateDataset | None, *, shuffle: bool) -> DataLoader[b.Batch]:
        """Wrap ``dataset`` in a loader; a shuffled one is seeded with ``seed``.

        Raises
        ------
        RuntimeError
            If ``dataset`` is ``None`` (``setup`` did not build it).
        """
        if dataset is None:
            raise RuntimeError("DataModule not set up for this stage")
        return DataLoader(
            dataset,
            batch_size=self._batch_size,
            shuffle=shuffle,
            num_workers=self._num_workers,
            persistent_workers=self._num_workers > 0,
            generator=torch.Generator().manual_seed(self._seed) if shuffle else None,
        )

    def train_dataloader(self) -> DataLoader[b.Batch]:
        """Return the shuffled training loader."""
        return self._loader(self._train_set, shuffle=True)

    def val_dataloader(self) -> DataLoader[b.Batch]:
        """Return the validation loader."""
        return self._loader(self._val_set, shuffle=False)

    def predict_dataloader(self) -> DataLoader[b.Batch]:
        """Return the test-file prediction loader."""
        return self._loader(self._predict_set, shuffle=False)
