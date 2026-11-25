"""
Helpful utility functions.
"""

from __future__ import annotations

__all__ = [
    "DotDict",
    "NameCached",
    "encode_value",
    "get_arg_names",
    "get_default_args",
    "hbtml_path",
    "split_strings",
]

import copy
import dataclasses
import inspect
import os

from hbtml._types import Any, Callable, ClassVar, Self, Sequence, cast


def hbtml_path(env_var: str, fallback: str) -> str:
    return os.getenv(env_var) or os.path.join(os.environ["HBTML_DATA_DIR"], fallback)


def edges_from_bins(bins: int, x_range: tuple[float, float]) -> tuple[float, ...]:
    """
    Returns the edges of *bins* equidistant bins in *x_range*.
    """
    return tuple(x_range[0] + i * (x_range[1] - x_range[0]) / bins for i in range(bins + 1))


def flatten_list(struct: list[Any]) -> list[Any]:
    result = []
    for item in struct:
        if isinstance(item, list):
            result.extend(flatten_list(item))
        else:
            result.append(item)
    return result


def encode_value(value: Any) -> str:
    """
    Returns a compact representation of *value* for names of runs and files, with "." replaced by "p" and "-" by "m",
    and items of lists and tuples joined by "x", e.g. 0.3 -> "0p3", 1e-5 -> "1em05" and [512, 64] -> "512x64".
    """
    if isinstance(value, (list, tuple)):
        return "x".join(encode_value(v) for v in value)
    if isinstance(value, bool):
        return str(int(value))
    if isinstance(value, float):
        value = f"{value:g}"
    return str(value).replace(".", "p").replace("-", "m").replace("+", "")


def split_strings(s: str | Sequence[str]) -> list[str]:
    """
    Splits one or multiple strings *s* by spaces, removes empty strings, and returns a flat list of substrings.
    """
    if isinstance(s, str):
        return [p for p in (p.strip() for p in s.split(" ")) if p]
    return sum(map(split_strings, s), [])


def get_arg_names(func: Callable[..., Any] | type) -> set[str]:
    """
    Returns the names of all arguments of *func*, or of the `__init__` of a class (without `self`), excluding `*args`
    and `**kwargs`.
    """
    return {
        name
        for name, param in inspect.signature(func).parameters.items()
        if param.kind not in (inspect.Parameter.VAR_POSITIONAL, inspect.Parameter.VAR_KEYWORD)
    }


def get_default_args(func: Callable[..., Any]) -> DotDict[str, Any]:
    """
    Returns the default values of all arguments of *func* that have one, e.g. to use them as cli defaults.
    """
    return DotDict(
        (name, param.default)
        for name, param in inspect.signature(func).parameters.items()
        if param.default is not inspect.Parameter.empty
    )


@dataclasses.dataclass(eq=False)
class NameCached:

    # unique name
    name: str

    # class-level cache for instances, separate per subclass
    _cache: ClassVar[dict[str, Self]] = {}

    def __init_subclass__(cls, **kwargs) -> None:
        super().__init_subclass__(**kwargs)
        cls._cache = {}

    # identity by class and name, which subclasses inherit when decorated with eq=False
    def __eq__(self, other: object) -> bool:
        return type(self) is type(other) and self.name == other.name  # type: ignore[attr-defined]

    def __hash__(self) -> int:
        return hash((type(self).__name__, self.name))

    @classmethod
    def new(cls, *args, cache: bool = True, **kwargs) -> Self:
        inst = cls(*args, **kwargs)
        if not cache:
            return inst
        if inst.name not in cls._cache:
            cls._cache[inst.name] = inst
        return cls._cache[inst.name]

    @classmethod
    def get(cls, name: str) -> Self:
        return cls._cache[name]

    @classmethod
    def all(cls) -> list[Self]:
        return list(cls._cache.values())


class DotDict[K, V](dict[K, V]):
    """
    Dictionary with attribute access to items.
    """

    @classmethod
    def wrap(cls, *args: Any, **kwargs: Any) -> Self:
        """
        Creates a dictionary from *args* and *kwargs*, forwarded to `dict`, with it and all nested dictionaries
        recursively converted to `DotDict` for deep attribute access.
        """
        def wrap(d: Any) -> Any:
            return cls((k, wrap(v)) for k, v in d.items()) if isinstance(d, dict) else d

        return wrap(dict(*args, **kwargs))

    def unwrap(self) -> dict[K, Any]:
        """
        Returns a copy of this dictionary with it and all nested `DotDict`'s converted to plain dictionaries.
        """
        def unwrap(d: Any) -> Any:
            return {k: unwrap(v) for k, v in d.items()} if isinstance(d, dict) else copy.deepcopy(d)

        return unwrap(self)

    def __getattr__(self, attr: str) -> V:
        try:
            return self[cast(K, attr)]
        except KeyError as e:
            raise AttributeError(f"'{type(self).__name__}' object has no attribute '{attr}'") from e

    def __setattr__(self, attr: str, value: V) -> None:
        self[cast(K, attr)] = value

    def __delattr__(self, attr: str) -> None:
        try:
            del self[cast(K, attr)]
        except KeyError as e:
            raise AttributeError(f"'{type(self).__name__}' object has no attribute '{attr}'") from e

    def copy(self) -> Self:
        return copy.deepcopy(self)
