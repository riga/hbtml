"""
Process and channel base classes.
"""

from __future__ import annotations

__all__ = [
    "Channel",
    "Process",
]

import dataclasses

from hbtml._types import Self
from hbtml.util import NameCached


@dataclasses.dataclass(eq=False)
class Process(NameCached):
    """
    General information of a process.
    """

    name: str  # unique name
    label: str  # for plotting
    color: str  # for plotting
    xsec: float = 0.0  # in pb at 13.6 TeV
    signal: bool = False  # if this process is a signal process
    children: list[Self] = dataclasses.field(default_factory=list)
    _weights: dict[str, float] = dataclasses.field(default_factory=dict)  # loaded from selected stats

    def __repr__(self) -> str:
        parts = [
            f"name={self.name}",
            f"label={self.label}",
            f"color={self.color}",
        ]
        if self.children:
            parts.append(f"children={len(self.children)}")
        else:
            parts.append("leaf")
        if self._weights:
            parts.append("weights loaded")
        return f"Process({', '.join(parts)})"

    @property
    def is_parent(self) -> bool:
        return bool(self.children)

    @property
    def is_leaf(self) -> bool:
        return not self.children


@dataclasses.dataclass(eq=False)
class Channel(NameCached):

    name: str  # unique name
    id: int  # unique id
    label: str  # for plotting
