# ruff: noqa: F401
"""
Custom type definitions and shorthands to simplify imports of types that are spread across multiple packages.
"""

from __future__ import annotations

__all__: list[str] = []

import sys
from collections.abc import (
    Callable,
    Collection,
    Generator,
    Hashable,
    Iterable,
    Iterator,
    KeysView,
    Mapping,
    MappingView,
    MutableMapping,
    Sequence,
    Sized,
    ValuesView,
)
from contextlib import AbstractContextManager
from io import TextIOWrapper
from types import GeneratorType, GenericAlias, ModuleType, TracebackType
from typing import (
    IO,
    TYPE_CHECKING,
    Annotated,
    Any,
    ClassVar,
    Final,
    Generic,
    Literal,
    Protocol,
    Self,
    TextIO,
    TypeVar,
    Union,
    cast,
    overload,
    override,
    runtime_checkable,
)

T = TypeVar("T")
T1 = TypeVar("T1")
T2 = TypeVar("T2")
T3 = TypeVar("T3")
K = TypeVar("K", bound=Hashable)
