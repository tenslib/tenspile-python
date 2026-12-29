# Types of the compiled module (src/lib.rs). It is the package's internals: use tenspile/__init__.py.
from collections.abc import Callable
from os import PathLike
from typing import Any

import numpy as np
import numpy.typing as npt

class TenspileError(ValueError): ...

def formats() -> list[str]: ...
def choices(path: str | PathLike[str]) -> list[tuple[str, str | None, list[int], str]]: ...
def plan(
    path: str | PathLike[str], recipe: str | None, formats: dict[str, str] | None
) -> list[tuple[str, list[int], str, int]]: ...
def save(
    path: str | PathLike[str],
    out: str | PathLike[str],
    recipe: str | None,
    formats: dict[str, str] | None,
    change: Callable[[str], npt.NDArray[np.uint8] | str | None] | None,
    imatrix: str | PathLike[str] | None,
    metadata: list[tuple[str, Any]],
    file_type: str | None,
) -> tuple[int, int]: ...
