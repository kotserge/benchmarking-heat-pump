"""The autoregressive paradigm view: sliding windows with a self-starting rollout.

Training windows slide over one trajectory's snapshot axis: ``t_in`` input frames ->
``t_out`` target frames, never crossing trajectories. With ``virtual_background``
(the default) an extended timeline prepends a synthetic snapshot 0 (day 0, uniform
background temperature, the simulation's true initial state), so training covers the
from-background transition every test rollout starts with. The test split ships no
temperature; its samples are rollout seeds (virtual state + statics + the full
conditioning series, no targets).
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

# The simulations' constant thermal initialization (paper §5) and its timeline day
BACKGROUND_TEMPERATURE_C = 10.0
VIRTUAL_DAY = 0.0

# Rollout start: the known uniform day-0 state, or the trajectory's own first t_in frames
type SeedMode = Literal["background", "data"]
SEED_MODES: tuple[SeedMode, ...] = ("background", "data")


# Datasets _______


class WindowedDataset(Dataset[b.Batch]):
    """AR windows over a labeled file, or rollout seeds over an inputs-only file.

    On the extended timeline, index 0 is the virtual snapshot when
    ``virtual_background`` is set, and stored snapshot ``k`` sits at extended index
    ``k + 1`` (``k`` otherwise).

    Raises
    ------
    ValueError
        If ``t_in``, ``t_out`` or ``stride`` is below 1, an inputs-only file is used
        without ``virtual_background``, or the window span exceeds the timeline.
    """

    def __init__(
        self,
        stepfile: StepFile,
        trajectories: Sequence[int] | np.ndarray,
        *,
        normalizer: Normalizer,
        t_in: int = 1,
        t_out: int = 1,
        stride: int = 1,
        virtual_background: bool = True,
        background_temperature: float = BACKGROUND_TEMPERATURE_C,
    ) -> None:
        # Validate the window arguments
        if min(t_in, t_out, stride) < 1:
            raise ValueError(f"t_in/t_out/stride must be >= 1, got {(t_in, t_out, stride)}")

        # Store the file, trajectories and timeline settings
        self._file = stepfile
        self._trajectories = np.asarray(trajectories, dtype=np.int64)
        self._normalizer = normalizer
        self._t_in, self._t_out = t_in, t_out
        self._virtual = virtual_background
        self._background = np.float32(background_temperature)

        # An inputs-only file has no observed state, so it needs the virtual background
        self._labeled = bool(stepfile.state_fields)
        self._state = stepfile.state_fields[0] if self._labeled else b.STATE_FIELD
        if not self._labeled and not virtual_background:
            raise ValueError(
                "an inputs-only file has no observed state: rollout seeds require "
                "virtual_background=True"
            )

        # Window start positions on the extended timeline; one rollout seed when unlabeled
        n_steps = int(stepfile.snapshot_days.shape[0])
        self._offset = 1 if virtual_background else 0
        n_extended = n_steps + self._offset
        span = t_in + t_out
        if self._labeled:
            if span > n_extended:
                raise ValueError(f"window span {span} exceeds the {n_extended}-step timeline")
            self._starts = list(range(0, n_extended - span + 1, stride))
        else:
            self._starts = [0]

    def __len__(self) -> int:
        """Return the number of windows (one seed per trajectory when unlabeled)."""
        return len(self._trajectories) * len(self._starts)

    def state_frame(self, trajectory: int, extended_index: int) -> np.ndarray:
        """Return one normalized state frame; extended index 0 is the virtual background."""
        if self._virtual and extended_index == 0:
            nx = self._file.coords["x"].shape[0]
            ny = self._file.coords["y"].shape[0]
            frame = np.full((nx, ny), self._background, dtype=np.float32)
        else:
            frame = self._file.read(self._state, trajectory, extended_index - self._offset)
        return self._normalizer.apply(self._state, frame)

    def conditioning(self, extended_indices: range) -> dict[str, torch.Tensor]:
        """Return normalized injection values and raw days over the window's timeline.

        Series keys are emitted only for series the file carries; a dataset without
        forcing series gets ``snapshot_days`` only.
        """
        # Simulation days, with VIRTUAL_DAY for the virtual snapshot
        sf, norm = self._file, self._normalizer
        days = np.asarray(
            [
                VIRTUAL_DAY
                if self._virtual and e == 0
                else float(sf.snapshot_days[e - self._offset])
                for e in extended_indices
            ],
            dtype=np.float32,
        )

        # Normalized series values, with the day-0 value for the virtual snapshot
        out: dict[str, torch.Tensor] = {b.KEY_SNAPSHOT_DAYS: torch.from_numpy(days)}
        for name, key in b.SERIES_KEYS.items():
            if name not in sf.series_fields:
                continue
            stored = sf.series(name)
            values = np.asarray(
                [
                    sf.day0_value(name) if self._virtual and e == 0 else stored[e - self._offset]
                    for e in extended_indices
                ],
                dtype=np.float32,
            )
            out[key] = torch.from_numpy(norm.apply(name, values))
        return out

    def __getitem__(self, index: int) -> b.Batch:
        """Return the ``index``-th window or rollout seed (keys: :mod:`ml.data.batch`)."""
        # Locate the trajectory and window start
        sf, norm = self._file, self._normalizer
        trajectory = int(self._trajectories[index // len(self._starts)])
        start = self._starts[index % len(self._starts)]

        # Static inputs and the trajectory index
        inputs = static_inputs(sf, norm, trajectory)
        sample: b.Batch = {
            b.KEY_INPUTS: torch.from_numpy(np.ascontiguousarray(inputs)),
            b.KEY_TRAJECTORY: torch.tensor(trajectory, dtype=torch.int64),
        }

        if self._labeled:
            # Training window: t_in state frames -> t_out targets, conditioning over both
            window = range(start, start + self._t_in + self._t_out)
            state_in = np.stack([self.state_frame(trajectory, e) for e in window[: self._t_in]])
            target = np.stack([self.state_frame(trajectory, e) for e in window[self._t_in :]])
            sample[b.KEY_STATE_IN] = torch.from_numpy(state_in)
            sample[b.KEY_TARGET] = torch.from_numpy(target)
            sample.update(self.conditioning(window))
        else:
            # Rollout seed: the virtual state + the full extended conditioning series
            n_extended = int(sf.snapshot_days.shape[0]) + self._offset
            sample[b.KEY_STATE_IN] = torch.from_numpy(self.state_frame(trajectory, 0)[np.newaxis])
            sample.update(self.conditioning(range(n_extended)))
        return sample


class RolloutEvalDataset(Dataset[b.Batch]):
    """Rollout-validation samples over a *labeled* file.

    One sample per trajectory: the seed state, the statics, the conditioning over
    the whole timeline, and the target trajectory the rollout is scored against —
    the labeled counterpart of the test file's rollout seeds.

    ``seed_mode="background"`` (the heat-pump default) seeds the single virtual
    day-0 frame and targets every stored snapshot. ``seed_mode="data"`` seeds the
    trajectory's own first ``t_in`` frames and targets the remainder (the
    initial-value-problem form, e.g. PDEBench).

    Raises
    ------
    ValueError
        If the file has no state field, ``seed_mode`` is unknown, or the seed frames
        leave nothing to roll out.
    """

    def __init__(
        self,
        stepfile: StepFile,
        trajectories: Sequence[int] | np.ndarray,
        *,
        normalizer: Normalizer,
        seed_mode: SeedMode = "background",
        t_in: int = 1,
        background_temperature: float = BACKGROUND_TEMPERATURE_C,
    ) -> None:
        # Validate the file, the seed mode and the seed length
        if not stepfile.state_fields:
            raise ValueError("rollout evaluation needs a labeled file")
        if seed_mode not in SEED_MODES:
            raise ValueError(f"unsupported rollout seed mode: {seed_mode!r} (known: {SEED_MODES})")

        n_steps = int(stepfile.snapshot_days.shape[0])
        self._virtual = seed_mode == "background"
        self._seed_frames = 1 if self._virtual else t_in
        if self._seed_frames >= n_steps + int(self._virtual):
            raise ValueError(
                f"seeding {self._seed_frames} frames leaves nothing to roll out over "
                f"a {n_steps}-step trajectory"
            )

        # Store the file; an internal WindowedDataset assembles frames and conditioning
        self._file = stepfile
        self._trajectories = np.asarray(trajectories, dtype=np.int64)
        self._normalizer = normalizer
        self._state = stepfile.state_fields[0]
        self._assembler = WindowedDataset(
            stepfile,
            self._trajectories,
            normalizer=normalizer,
            t_in=t_in,
            virtual_background=self._virtual,
            background_temperature=background_temperature,
        )

    def __len__(self) -> int:
        """Return the number of trajectories (one sample each)."""
        return len(self._trajectories)

    def __getitem__(self, index: int) -> b.Batch:
        """Return the ``index``-th trajectory's seed, conditioning and target."""
        sf, norm = self._file, self._normalizer
        trajectory = int(self._trajectories[index])

        inputs = static_inputs(sf, norm, trajectory)
        n_extended = int(sf.snapshot_days.shape[0]) + int(self._virtual)

        # Seed frames start the extended timeline; the target is everything after them
        seed = np.stack(
            [self._assembler.state_frame(trajectory, e) for e in range(self._seed_frames)]
        )
        target = norm.apply(self._state, sf.read(self._state, trajectory))
        if not self._virtual:
            target = target[self._seed_frames :]

        # Assemble the sample with the whole-timeline conditioning
        sample: b.Batch = {
            b.KEY_INPUTS: torch.from_numpy(np.ascontiguousarray(inputs)),
            b.KEY_TRAJECTORY: torch.tensor(trajectory, dtype=torch.int64),
            b.KEY_STATE_IN: torch.from_numpy(np.ascontiguousarray(seed)),
            b.KEY_TARGET: torch.from_numpy(np.ascontiguousarray(target)),
        }
        sample.update(self._assembler.conditioning(range(n_extended)))
        return sample


# DataModule _______


class WindowedDataModule(LightningDataModule):
    """Train/val windows from the labeled file; rollout seeds from the test file.

    Train and val share the seeded trajectory split. The normalizer comes from the
    labeled file (an inputs-only file lacks state statistics), so predict-only use
    requires ``train_file`` too. ``split_seed`` draws the validation split and is
    fixed per campaign across run seeds; ``seed`` seeds the training shuffle.
    ``seed_mode`` sets both the training windows' virtual background and the
    rollout seed: ``"background"`` uses the known day-0 state, ``"data"`` the
    trajectory's own frames.

    Raises
    ------
    ValueError
        If ``train_file`` is ``None`` or ``seed_mode`` is unknown.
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
        t_in: int = 1,
        t_out: int = 1,
        stride: int = 1,
        seed_mode: SeedMode = "background",
        background_temperature: float = BACKGROUND_TEMPERATURE_C,
    ) -> None:
        super().__init__()

        # Validate the train file and the seed mode
        if train_file is None:
            raise ValueError(
                "WindowedDataModule needs the labeled train file (state statistics for "
                "the virtual background come from it)"
            )
        if seed_mode not in SEED_MODES:
            raise ValueError(f"unsupported rollout seed mode: {seed_mode!r} (known: {SEED_MODES})")

        # Store the loader and window settings
        self._train_file = Path(train_file)
        self._test_file = None if test_file is None else Path(test_file)
        self._seed = seed
        self._split_seed = split_seed
        self._val_fraction = val_fraction
        self._batch_size = batch_size
        self._num_workers = num_workers
        self._strategy: Strategy = normalization
        self._seed_mode: SeedMode = seed_mode
        self._window_args = {
            "t_in": t_in,
            "t_out": t_out,
            "stride": stride,
            "virtual_background": seed_mode == "background",
            "background_temperature": background_temperature,
        }

        self.normalizer: Normalizer | None = None
        self._train_set: WindowedDataset | None = None
        self._val_set: WindowedDataset | None = None
        self._predict_set: WindowedDataset | None = None
        self._train_stepfile: StepFile | None = None
        self._val_indices: np.ndarray | None = None

    def setup(self, stage: str | None = None) -> None:
        """Build the train/val sets from the train file and the predict set from the test file.

        ``stage`` is ignored; each set is built once.
        """
        # Train/val windows and the normalizer from the train file
        if self._train_set is None:
            sf = StepFile(self._train_file)
            self.normalizer = sf.normalizer(self._strategy)
            train_idx, val_idx = trajectory_split(
                sf.n_trajectories, seed=self._split_seed, val_fraction=self._val_fraction
            )
            self._train_set = WindowedDataset(
                sf, train_idx, normalizer=self.normalizer, **self._window_args
            )
            self._val_set = WindowedDataset(
                sf, val_idx, normalizer=self.normalizer, **self._window_args
            )
            # Kept for the cadenced rollout validation (rollout_dataloader)
            self._train_stepfile = sf
            self._val_indices = val_idx

        # Rollout seeds from the test file, with the train file's normalizer
        if self._test_file is not None and self._predict_set is None:
            assert self.normalizer is not None
            sf_test = StepFile(self._test_file)
            self._predict_set = WindowedDataset(
                sf_test,
                np.arange(sf_test.n_trajectories),
                normalizer=self.normalizer,
                **self._window_args,
            )

    def _loader(self, dataset: WindowedDataset | None, *, shuffle: bool) -> DataLoader[b.Batch]:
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
        """Return the validation window loader."""
        return self._loader(self._val_set, shuffle=False)

    def predict_dataloader(self) -> DataLoader[b.Batch]:
        """Return the test-file rollout-seed loader."""
        return self._loader(self._predict_set, shuffle=False)

    def rollout_dataloader(
        self, limit: int | None = None, *, rank: int = 0, world_size: int = 1
    ) -> DataLoader[b.Batch]:
        """Build a loader of rollout-validation samples over (the first ``limit``) val trajectories.

        With ``world_size > 1`` the trajectories are sharded strided by ``rank``.
        Batch size is fixed at 1: each sample carries a full target trajectory.

        Raises
        ------
        RuntimeError
            If ``setup`` has not run.
        """
        if self._train_stepfile is None or self._val_indices is None:
            raise RuntimeError("DataModule not set up")
        assert self.normalizer is not None
        trajectories = self._val_indices if limit is None else self._val_indices[:limit]
        # Lightning's sampler does not wrap this hand-built loader, so shard here (strided)
        if world_size > 1:
            trajectories = trajectories[rank::world_size]
        dataset = RolloutEvalDataset(
            self._train_stepfile,
            trajectories,
            normalizer=self.normalizer,
            seed_mode=self._seed_mode,
            t_in=int(self._window_args["t_in"]),
            background_temperature=float(self._window_args["background_temperature"]),
        )
        return DataLoader(dataset, batch_size=1, shuffle=False, num_workers=0)
