"""
Batched data samplers.
"""

from __future__ import annotations

__all__ = [
    "MultiSampler",
    "Sampler",
    "SingleSampler",
    "leaf_weight",
    "print_sampler_tree",
]

import enum
import functools
import math

import torch
from rich import box
from rich.console import Console
from rich.markup import escape
from rich.table import Table

from hbtml._types import Any, Iterator, Mapping, Protocol, Sequence, cast, runtime_checkable


class SamplerExhausted(Exception):
    """
    Raised when a sampler is exhausted and cannot provide more samples.
    """


@runtime_checkable
class Sampler(Protocol):
    """
    Interface of samplers that yield batches of events from one or more tensors with custom interface methods. The
    *repeat* behavior is fixed per instance, and *generator* must reside on *device*.
    """

    repeat: bool
    device: torch.device
    generator: torch.Generator

    def __len__(self) -> int: ...

    @property
    def n_tensors(self) -> int: ...

    @property
    def fresh(self) -> bool: ...

    @property
    def exhausted(self) -> bool: ...

    def reset(self) -> None: ...

    def sample(self, batch_size: int) -> tuple[torch.Tensor, ...]: ...

    def iter(self, batch_size: int) -> Iterator[tuple[torch.Tensor, ...]]: ...

    def n_batches(self, batch_size: int) -> int: ...


class SingleSampler(Sampler):
    """
    Sampler over one or more tensors on the same device that share their first (sample) dimension. Events are drawn
    without replacement within an epoch, in random order with *shuffle*, or sequentially otherwise. With *repeat*, a
    batch reaching the end of an epoch is filled up from a new epoch, so every batch has exactly the requested size.
    Otherwise, the last batch might be smaller.
    """

    def __init__(
        self,
        *tensors: torch.Tensor,
        shuffle: bool = True,
        repeat: bool = True,
        generator: torch.Generator | None = None,
    ) -> None:
        super().__init__()

        # tensor checks
        if not tensors:
            raise ValueError("at least one tensor is required")
        # check that devices are identical
        self.device = tensors[0].device
        for i, t in enumerate(tensors[1:], start=1):
            if t.device != self.device:
                raise ValueError(f"device of tensor {i} ({t.device}) does not match first tensor ({self.device})")

        # set attributes
        self.tensors = tensors
        self.shuffle = bool(shuffle)
        self.repeat = bool(repeat)
        if generator is None:
            self.generator = torch.Generator(device=self.device)
            self.generator.seed()
        elif generator.device != self.device:
            raise ValueError(f"device of generator ({generator.device}) does not match first tensor ({self.device})")
        else:
            self.generator = generator

        # validate sizes
        if len(self) == 0:
            raise ValueError("tensors must not be empty")
        for i, t in enumerate(tensors[1:], start=1):
            if len(t) != len(self):
                raise ValueError(f"length of tensor {i} ({len(t)}) does not match first tensor ({len(self)})")

        # state attributes
        self._pos = 0
        self._perm = self._new_perm()

    def __len__(self) -> int:
        return len(self.tensors[0])

    @property
    def n_tensors(self) -> int:
        return len(self.tensors)

    @property
    def fresh(self) -> bool:
        return self._pos == 0

    @property
    def exhausted(self) -> bool:
        return self._pos == len(self)

    def _new_perm(self) -> torch.Tensor:
        return (
            torch.randperm(len(self), generator=self.generator, device=self.device)
            if self.shuffle
            else torch.arange(len(self), device=self.device)
        )

    def reset(self) -> None:
        self._pos = 0
        self._perm = self._new_perm()

    def sample_indices(self, batch_size: int) -> torch.Tensor:
        """
        Returns the next *batch_size* event indices, starting new epochs as needed.
        """
        if len(self) == 0:
            raise SamplerExhausted("no events")

        if batch_size < 1:
            raise ValueError("batch_size must be at least 1")

        chunks = []
        n_missing = batch_size
        while n_missing > 0:
            # when the end is reached, start a new epoch and create new permutation of indices
            if self.exhausted:
                # stop here when not repeating
                if not self.repeat:
                    break
                # reset state
                self._perm = self._new_perm()
                self._pos = 0
            # fill chunks
            n_left = len(self) - self._pos
            n = min(n_missing, n_left)
            chunks.append(self._perm[self._pos:self._pos + n])
            self._pos += n
            n_missing -= n

        if not chunks:
            raise SamplerExhausted("no samples collected")

        return chunks[0] if len(chunks) == 1 else torch.cat(chunks)

    def sample(self, batch_size: int) -> tuple[torch.Tensor, ...]:
        """
        Returns the next batch of *batch_size* events, one tensor per input tensor.
        """
        idx = self.sample_indices(batch_size)
        if len(idx) == 0:
            raise SamplerExhausted("no samples collected")

        return tuple(t[idx] for t in self.tensors)

    def iter(self, batch_size: int) -> Iterator[tuple[torch.Tensor, ...]]:
        if not self.repeat and not self.fresh:
            raise ValueError("iterating without repeat requires reset() before iterating")

        while True:
            try:
                batch = self.sample(batch_size)
            except SamplerExhausted:
                break

            yield batch

            # when not repeating, stop if exhausted all events
            if not self.repeat and self.exhausted:
                break

    def n_batches(self, batch_size: int) -> int:
        """
        Returns the number of batches of *batch_size* that `iter` yields, which is only defined without repeat.
        """
        if self.repeat:
            raise ValueError("the number of batches is undefined in repeat mode")
        return math.ceil(len(self) / batch_size)


class Allocation(enum.StrEnum):
    EXACT = enum.auto()
    MULTINOMIAL = enum.auto()


@functools.cache
def compute_batch_sizes_exact(
    normalized_weights: tuple[float, ...],
    batch_size: int,
) -> list[int]:
    batch_sizes = [math.floor(w * batch_size) for w in normalized_weights]
    # in case of uneven splitting, add the remainder to the first split
    batch_sizes[0] += batch_size - sum(batch_sizes)
    return batch_sizes


def compute_batch_sizes_multinomial(
    normalized_weights: tuple[float, ...],
    batch_size: int,
    generator: torch.Generator | None = None,
) -> list[int]:
    # multinomial allocation works for any batch size
    probs = torch.tensor(normalized_weights, device=None if generator is None else generator.device)
    idx = torch.multinomial(probs, batch_size, replacement=True, generator=generator)
    return torch.bincount(idx, minlength=len(normalized_weights)).tolist()


class MultiSampler(Sampler):
    """
    Sampler combining multiple weighted samplers that must agree in *repeat*, *device* and number of tensors. Shuffling
    is controlled by the individual samplers. With *repeat*, each batch is composed of events from all samplers
    according to their weights, see `Allocation`. Otherwise, samplers are drained one after another.
    """

    def __init__(
        self,
        *weight_and_samplers: tuple[float, Sampler],
        repeat: bool = True,
        generator: torch.Generator | None = None,
        allocation: Allocation | str = Allocation.EXACT,
    ) -> None:
        super().__init__()

        # sampler checks
        if not weight_and_samplers:
            raise ValueError("at least one (weight, sampler) pair must be provided")

        # set attributes
        self.repeat = bool(repeat)
        self.allocation = Allocation(allocation)

        # fill samplers and weights
        self.samplers: list[Sampler] = []
        self.weights: list[float] = []
        n_tensors = -1
        for i, obj in enumerate(weight_and_samplers):
            # check and unpack
            if not isinstance(obj, (list, tuple)) or len(obj) != 2:
                raise ValueError("each argument must be a tuple of (weight, sampler)")
            weight, sampler = obj
            # validate and add weight
            if weight <= 0:
                raise ValueError(f"weight must be positive, got {weight}")
            self.weights.append(float(weight))
            # validate and add sampler
            if not isinstance(sampler, Sampler):
                raise ValueError(f"second element must be a Sampler, got '{sampler}' for sampler {i}")
            if sampler.repeat != self.repeat:
                raise ValueError(
                    f"sampler repeat flag must match, expected {self.repeat}, got {sampler.repeat} for sampler {i}",
                )
            if i == 0:
                n_tensors = sampler.n_tensors
                self.device = sampler.device
            elif sampler.n_tensors != n_tensors:
                raise ValueError(
                    f"all samplers must have the same number of tensors, found {n_tensors} for sampler 0 but "
                    f"{sampler.n_tensors} for sampler {i}",
                )
            elif sampler.device != self.device:
                raise ValueError(
                    f"all samplers must have the same device, found {self.device} for sampler 0 but "
                    f"{sampler.device} for sampler {i}",
                )
            self.samplers.append(sampler)

        # set generator after device and samplers are set
        if generator is None:
            self.generator = torch.Generator(device=self.device)
            self.generator.seed()
        elif generator.device != self.device:
            raise ValueError(
                f"generator device must match sampler device, expected {self.device}, got {generator.device}",
            )
        else:
            self.generator = generator

        # compute normalized weights
        total_weight = sum(self.weights)
        self._normalized_weights = tuple(w / total_weight for w in self.weights)

    def __len__(self) -> int:
        return sum(map(len, self.samplers))

    @property
    def n_tensors(self) -> int:
        return self.samplers[0].n_tensors

    @property
    def fresh(self) -> bool:
        return all(sampler.fresh for sampler in self.samplers)

    @property
    def exhausted(self) -> bool:
        return all(sampler.exhausted for sampler in self.samplers)

    @property
    def normalized_weights(self) -> tuple[float, ...]:
        return self._normalized_weights

    def _compute_batch_sizes(self, batch_size: int) -> list[int]:
        if self.allocation == Allocation.EXACT:
            return compute_batch_sizes_exact(self._normalized_weights, batch_size)

        if self.allocation == Allocation.MULTINOMIAL:
            return compute_batch_sizes_multinomial(self._normalized_weights, batch_size, generator=self.generator)

        raise ValueError(f"unsupported allocation strategy '{self.allocation}'")

    def reset(self) -> None:
        for sampler in self.samplers:
            sampler.reset()

    def sample(self, batch_size: int) -> tuple[torch.Tensor, ...]:
        if batch_size < 1:
            raise ValueError("batch_size must be at least 1")

        # prepare lists for output tensors to concat, including an extra one for sampler weights if requested
        tensor_lists: list[list[torch.Tensor]] = [[] for _ in range(self.n_tensors)]

        # helper to count the number of collected samples across samplers, using the first output
        n_collected = lambda: sum(len(t) for t in tensor_lists[0])

        if self.repeat:
            # draw from each sampler with partial batch sizes, then concatenate the results
            batch_sizes = self._compute_batch_sizes(batch_size)
            for sampler, b_size in zip(self.samplers, batch_sizes):
                # skip zero size, which might happen in e.g. multinomial mode
                if b_size < 1:
                    continue
                sampled = sampler.sample(b_size)
                for i, s in enumerate(sampled):
                    tensor_lists[i].append(s)

        else:
            # iterate over samplers in order until exhausted
            for sampler in self.samplers:
                if sampler.exhausted:
                    continue
                n_missing = batch_size - n_collected()
                sampled = sampler.sample(n_missing)
                for i, s in enumerate(sampled):
                    tensor_lists[i].append(s)
                if n_collected() >= batch_size:
                    break

        if n_collected() == 0:
            raise SamplerExhausted("no samples collected")

        # concat and return
        tensors = tuple(torch.cat(t, dim=0) for t in tensor_lists)
        return tensors

    def iter(self, batch_size: int) -> Iterator[tuple[torch.Tensor, ...]]:
        if not self.repeat and not self.fresh:
            raise ValueError("iterating without repeat requires reset() before iterating")

        while True:
            try:
                batch = self.sample(batch_size)
            except SamplerExhausted:
                break

            yield batch

    def n_batches(self, batch_size: int) -> int:
        """
        Returns the number of batches of *batch_size* that `iter` yields, which is only defined without repeat. Batches
        are filled across samplers, so only the last one is partial.
        """
        if self.repeat:
            raise ValueError("the number of batches is undefined in repeat mode")
        return math.ceil(len(self) / batch_size)

    def iter_flat(self, batch_size: int) -> Iterator[tuple[tuple[int, ...], tuple[torch.Tensor, ...]]]:
        if self.repeat:
            raise ValueError("iter_flat does not support repeat mode")
        if not self.fresh:
            raise ValueError("iter_flat requires reset() before iterating")

        for i, sampler in enumerate(self.samplers):
            if isinstance(sampler, MultiSampler):
                for indices, sample in sampler.iter_flat(batch_size):
                    yield (i, *indices), sample
            else:
                for sample in sampler.iter(batch_size):
                    yield (i,), sample

    def n_batches_flat(self, batch_size: int) -> int:
        """
        Returns the number of batches of *batch_size* that `iter_flat` yields, which is only defined without repeat.
        Each leaf sampler is drained separately and ends with its own partial batch.
        """
        if self.repeat:
            raise ValueError("the number of batches is undefined in repeat mode")
        return sum(
            sampler.n_batches_flat(batch_size) if isinstance(sampler, MultiSampler) else sampler.n_batches(batch_size)
            for sampler in self.samplers
        )


def leaf_weight(sampler: MultiSampler, i: int, j: int) -> float:
    """
    Returns the per-event weight of leaf sampler *j* of the child *i* of a two-level *sampler*, such that weighted sums
    over all its events match the composition of sampled batches given by the normalized weights on both levels.
    """
    child = cast(MultiSampler, sampler.samplers[i])
    n_events = len(child.samplers[j])
    if n_events == 0:
        return 0.0
    return sampler.normalized_weights[i] * child.normalized_weights[j] / n_events


def print_sampler_tree(
    sampler: Sampler,
    names: Mapping[str, Any] | Sequence[str] | None = None,
    name: str | None = None,
    bar_width: int = 16,
    batch_size: int | None = None,
) -> None:
    """
    Prints the tree of a *sampler* as a table with allocations, events, weights and batch shares of leaves. *names*
    labels children, as a sequence or a mapping to the *names* of each child, and *name* the sampler itself.
    """
    # colors of labels, weights and batch share bars of child samplers per depth, starting with the children of the
    # root at depth 1
    label_colors = ("yellow", "cyan")
    bar_colors = ("yellow", "cyan")
    label_color = lambda depth: label_colors[min(depth, len(label_colors)) - 1]
    bar_color = lambda depth: bar_colors[min(depth, len(bar_colors)) - 1]

    def bar(frac: float, color: str) -> str:
        # bar with a resolution of one eighth of a character
        full, rest = divmod(round(frac * bar_width * 8), 8)
        filled = "█" * full + ("", "▏", "▎", "▍", "▌", "▋", "▊", "▉")[rest]
        return f"[{color}]{filled}[/][dim]{'·' * (bar_width - len(filled))}[/]"

    def leaf_shares(s: Sampler, share: float) -> list[float]:
        if not isinstance(s, MultiSampler):
            return [share]
        return [x for c, w in zip(s.samplers, s.normalized_weights) for x in leaf_shares(c, share * w)]

    def allocation(s: Sampler) -> str:
        return str(s.allocation) if isinstance(s, MultiSampler) else ""

    def label(s: Sampler, text: str | None, prefix: str, color: str) -> str:
        text_str = f"[{color}]{escape(text)}[/] " if text else ""
        return f"[dim]{prefix}[/]{text_str}[dim]{type(s).__name__}[/]"

    # share at full bar width, absolute when a share exceeds 80%, otherwise such that the largest spans 80%
    max_share = max(leaf_shares(sampler, 1.0))
    full_share = 1.0 if max_share > 0.8 or max_share == 0 else max_share / 0.8

    table = Table(box=box.SIMPLE_HEAD, header_style="bold", pad_edge=False, show_edge=False)
    table.add_column("Layout", no_wrap=True)
    table.add_column("Allocation", no_wrap=True)
    table.add_column("Events", justify="right", no_wrap=True)
    table.add_column("Weight", no_wrap=True)
    table.add_column("Batch composition", no_wrap=True)
    if batch_size:
        table.add_column("Batches / epoch", justify="right", no_wrap=True)

    def add_children(
        parent: MultiSampler,
        names: Mapping[str, Any] | Sequence[str] | None,
        prefix: str,
        share: float,
        depth: int,
    ) -> None:
        n = len(parent.samplers)
        if names is not None and len(names) != n:
            raise ValueError(f"got {len(names)} names for {n} child samplers")
        labels = list(names) if names is not None else [None] * n
        child_names = list(names.values()) if isinstance(names, Mapping) else [None] * n
        for i, (child, text, grandchild_names) in enumerate(zip(parent.samplers, labels, child_names)):
            branch, indent = ("╰─ ", "   ") if i == n - 1 else ("├─ ", "│  ")
            weight = parent.normalized_weights[i]
            child_share = share * weight
            share_str = ""
            bpe_str = ""
            if not isinstance(child, MultiSampler):
                share_str = f"{bar(child_share / full_share, bar_color(depth))} {child_share:6.1%}"
                if batch_size:
                    bpe_str = f"{round(len(child) / (child_share * batch_size)):_}"
            row = [
                label(child, text, prefix + branch, label_color(depth)),
                str(child.allocation) if isinstance(child, MultiSampler) else "",
                f"[{label_color(depth)}]{len(child):_}[/]",
                f"[dim]{prefix + branch}[/][{label_color(depth)}]{weight:.1%}[/]",
                share_str,
            ]
            if batch_size:
                row.append(bpe_str)
            table.add_row(*row)
            if isinstance(child, MultiSampler):
                add_children(child, grandchild_names, prefix + indent, child_share, depth + 1)

    table.add_row(label(sampler, name, "", "bold"), allocation(sampler), f"[bold]{len(sampler):_}[/]", "", "")
    if isinstance(sampler, MultiSampler):
        add_children(sampler, names, "", 1.0, 1)

    Console(highlight=False).print(table)
