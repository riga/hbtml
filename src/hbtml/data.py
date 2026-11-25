"""
Tools for handling training data.
"""

from __future__ import annotations

__all__ = [
    "EventData",
    "TrainingClass",
    "TrainingFeatures",
    "build_sampler",
    "load_training_data",
]

import dataclasses
import glob
import hashlib
import os
import shutil
import tempfile

import awkward as ak
import numpy as np
import torch

from hbtml._types import Any, Collection, Literal, Protocol, Self
from hbtml.processes import Channel, Process
from hbtml.samplers import MultiSampler, SingleSampler
from hbtml.util import hbtml_path


@dataclasses.dataclass
class EventData:
    """
    Per-event tensors of a leaf process, with the event number on the cpu and all other tensors on a common device.
    *inputs* can be passed to samplers and models in their order.
    """

    event_number: torch.Tensor
    event_weight: torch.Tensor
    inputs: dict[str, torch.Tensor]

    def __post_init__(self) -> None:
        # check that all tensors have the same number of events
        for name, t in {"event_weight": self.event_weight, **self.inputs}.items():
            if len(t) != len(self):
                raise ValueError(f"{name} has length {len(t)}, expected {len(self)}")

    def __len__(self) -> int:
        return len(self.event_number)

    def select(self, mask: torch.Tensor) -> Self:
        """
        Returns new event data containing only events selected by the boolean *mask*.
        """
        return type(self)(
            event_number=self.event_number[mask.to(self.event_number.device)],
            event_weight=self.event_weight[mask.to(self.event_weight.device)],
            inputs={name: t[mask.to(t.device)] for name, t in self.inputs.items()},
        )

    def state(self) -> dict[str, Any]:
        """
        Returns all tensors on the cpu, e.g. for caching, see `from_state`.
        """
        return {
            "event_number": self.event_number.cpu(),
            "event_weight": self.event_weight.cpu(),
            "inputs": {name: t.cpu() for name, t in self.inputs.items()},
        }

    @classmethod
    def from_state(cls, state: dict[str, Any], device: torch.device | str = "cpu") -> Self:
        """
        Creates event data from a *state*, placing all but the event number on *device*.
        """
        return cls(
            event_number=state["event_number"],
            event_weight=state["event_weight"].to(device),
            inputs={name: t.to(device) for name, t in state["inputs"].items()},
        )


@dataclasses.dataclass
class TrainingClass:
    name: str
    label: int
    sampler_weight: float
    processes: dict[str, dict[str, Any]]
    # defined in set_data, mapping leaf process name -> event data
    train_data: dict[str, EventData] = dataclasses.field(init=False)
    valid_data: dict[str, EventData] = dataclasses.field(init=False)
    train_labels: dict[str, torch.Tensor] = dataclasses.field(init=False)
    valid_labels: dict[str, torch.Tensor] = dataclasses.field(init=False)

    def __post_init__(self) -> None:
        if not self.processes:
            raise ValueError(f"training class '{self.name}' has no processes")
        for process_name in self.processes:
            if not Process.get(process_name).is_leaf:
                raise ValueError(f"only leaf processes are supported, got '{process_name}' in '{self.name}'")
            if (weight := self.process_weight(process_name)) < 0:
                raise ValueError(f"weight of process '{process_name}' in '{self.name}' must be >= 0, got {weight}")

    def process_weight(self, process_name: str) -> float:
        return float(self.processes[process_name].get("weight", 1.0))

    def __len__(self) -> int:
        try:
            return sum(len(d) for d in [*self.train_data.values(), *self.valid_data.values()])
        except AttributeError as e:
            raise RuntimeError("data has not been set") from e

    def set_data(
        self,
        train_data: dict[str, EventData],
        valid_data: dict[str, EventData],
        label_dtype: torch.dtype = torch.int64,
    ) -> None:
        self.train_data = train_data
        self.valid_data = valid_data
        self.train_labels = self._create_labels(train_data, label_dtype)
        self.valid_labels = self._create_labels(valid_data, label_dtype)

    def _create_labels(self, data: dict[str, EventData], label_dtype: torch.dtype) -> dict[str, torch.Tensor]:
        return {
            process_name: torch.full((len(d),), self.label, dtype=label_dtype, device=d.event_weight.device)
            for process_name, d in data.items()
        }

    @property
    def data_keys(self) -> list[str]:
        return list(self.train_data.keys())


class TrainingFeatures(Protocol):

    def __init__(self, n_cands: int = 0) -> None: ...

    def branches(self) -> set[str]: ...

    def features(self, events: ak.Array) -> dict[str, torch.Tensor]: ...

    def meta(self) -> dict[str, Any]: ...


def _load_data(
    process_name: str,
    features: TrainingFeatures,
    *,
    channel: Channel | str | Collection[Channel | str] | None = None,
    max_files: int | None = None,
    device: torch.device | str = "cpu",
    cache_path: str | None = None,
) -> EventData:
    # find process
    process = Process.get(process_name)
    if not process.is_leaf:
        raise ValueError(f"only leaf processes are supported, got '{process_name}'")

    # resolve channel ids
    channel_ids: list[int] | None = None
    if channel is not None:
        channels = [channel] if isinstance(channel, (Channel, str)) else channel
        channel_ids = sorted((Channel.get(c) if isinstance(c, str) else c).id for c in channels)

    # determine files to load
    mc_path = hbtml_path("HBTML_MC_DIR", "mc")
    process_path = os.path.join(mc_path, process_name)
    files = sorted(glob.glob(os.path.join(process_path, "*.parquet")))
    if not files:
        raise FileNotFoundError(f"no selected files found for process '{process_name}' in {process_path}")
    if max_files is not None:
        files = files[:max_files]

    # load from the cache when existing
    cache_file = None
    if cache_path is not None:
        # hash based on names and sizes of the input files to detect changes
        key = repr((
            process.name,
            type(features).__name__,
            vars(features),
            [(os.path.basename(f), os.path.getsize(f)) for f in files],
            channel_ids,
        ))
        h = hashlib.sha256(key.encode()).hexdigest()[:16]
        cache_file = os.path.join(cache_path, f"{process.name}_{h}.pt")
        if os.path.exists(cache_file):
            return EventData.from_state(torch.load(cache_file, weights_only=False), device=device)

    # load events and apply the channel selection
    branches = {"event", "event_weight"} | features.branches()
    columns = sorted(branches) if branches else None
    events: ak.Array = ak.concatenate(
        [ak.from_parquet(f, columns=columns) for f in files],
        axis=0,
    )
    if channel_ids is not None:
        events = events[np.isin(np.asarray(events.channel_id), channel_ids)]

    # build features, with tensors being per-event inputs and everything else additional information
    event_weight = torch.from_numpy(np.asarray(events.event_weight))
    inputs = features.features(events)
    data = EventData(
        event_number=torch.from_numpy(np.asarray(events.event, dtype=np.int64)),
        event_weight=event_weight.to(device),
        inputs={name: t.to(device) for name, t in inputs.items()},
    )
    del events

    # write to the cache, via a temporary file to never leave a partial one behind, which is removed on errors and
    # otherwise moved into place
    if cache_file is not None:
        os.makedirs(os.path.dirname(cache_file), exist_ok=True)
        with tempfile.NamedTemporaryFile(suffix=".pt", delete_on_close=False) as tmp:
            torch.save(data.state(), tmp)
            tmp.close()
            shutil.move(tmp.name, cache_file)

    return data


def load_training_data(
    training_classes: Collection[TrainingClass],
    features: TrainingFeatures,
    *,
    n_folds: int,
    train_folds: Collection[int],
    valid_split: float,
    generator: torch.Generator,
    **kwargs: Any,
) -> None:
    """
    Loads event data with *features* of all leaf processes of *training_classes* and sets their train and valid data,
    split by event number modulo *n_folds*. *kwargs* (channel, max_files, device, cache_path) are forwarded to
    `_load_data`, which keeps only events in *channel* when given, places all but the event number on *device*, and
    caches results in *cache_path* when given.
    """
    if not (0 < valid_split < 1):
        raise ValueError(f"valid_split must be between 0 and 1, got {valid_split}")

    for training_class in training_classes:
        train_data: dict[str, EventData] = {}
        valid_data: dict[str, EventData] = {}
        for process_name in training_class.processes:
            print(f"loading data for process '{process_name}'")
            data = _load_data(process_name, features, **kwargs)
            fold_mask = torch.isin(data.event_number % n_folds, torch.tensor(list(train_folds)))
            valid_mask = torch.rand(len(data), generator=generator) < valid_split
            train_data[process_name] = data.select(fold_mask & ~valid_mask)
            valid_data[process_name] = data.select(fold_mask & valid_mask)
        training_class.set_data(train_data, valid_data)


def build_sampler(
    training_classes: Collection[TrainingClass],
    split: Literal["train", "valid"],
    *,
    shuffle: bool,
    repeat: bool,
    generator: torch.Generator,
) -> MultiSampler:
    """
    Returns a sampler over the *split* data of all *training_classes*, combining one sampler per class, yielding labels,
    event weights and all inputs. Classes are weighted by their sampler weight, and processes within a class by their
    summed event weights times their process weight.
    """
    if split not in ("train", "valid"):
        raise ValueError(f"split must be 'train' or 'valid', got '{split}'")

    class_samplers = []
    for training_class in training_classes:
        data: dict[str, EventData] = getattr(training_class, f"{split}_data")
        labels: dict[str, torch.Tensor] = getattr(training_class, f"{split}_labels")
        process_samplers = []
        for leaf_name, leaf_data in data.items():
            if len(leaf_data.event_weight) == 0:
                raise ValueError(f"no events found for process '{leaf_name}'")
            sample_data = (labels[leaf_name], leaf_data.event_weight, *leaf_data.inputs.values())
            process_sampler = SingleSampler(*sample_data, shuffle=shuffle, repeat=repeat, generator=generator)
            process_weight = float(leaf_data.event_weight.sum()) * training_class.process_weight(leaf_name)
            process_samplers.append((process_weight, process_sampler))
        class_sampler = MultiSampler(*process_samplers, repeat=repeat, allocation="multinomial", generator=generator)
        class_samplers.append(class_sampler)

    sampler = MultiSampler(
        *((tc.sampler_weight, class_sampler) for tc, class_sampler in zip(training_classes, class_samplers)),
        repeat=repeat,
        allocation="exact",
        generator=generator,
    )
    return sampler
