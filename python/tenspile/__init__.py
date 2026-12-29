"""Make GGUF model files from Python, choosing the number format of every tensor.

    >>> import tensformats, tenspile
    >>> model = tensformats.open("my-fine-tune/")
    >>> tenspile.save(model, "mine.gguf", "Q6_K")

or with a format for each tensor:

    >>> def choose(t):
    ...     if "embed_tokens" in t.name: return "IQ4_XS"
    ...     if "v_proj" in t.name:       return "Q8_0"
    ...     return "Q6_K"
    >>> tenspile.save(model, "mine.gguf", choose)

The tensors are read, converted and written one at a time, so a model larger than memory can be converted.
"""

from __future__ import annotations

import os
from collections.abc import Callable, Mapping
from pathlib import Path
from typing import Any, NamedTuple, Union

import numpy as np
import tensformats
from tensformats import Model, Tensor, _files

from . import _native
from ._native import TenspileError

__all__ = ["save", "plan", "Planned", "FORMATS", "TenspileError"]

FORMATS: tuple[str, ...] = tuple(_native.formats())
"""The formats a tensor can be written in: ``"Q6_K"``, ``"IQ4_XS"``, ``"F16"``, ..."""

Formats = Union[str, "os.PathLike[str]", Callable[[Tensor], str]]
"""How the formats are given: one format's name for every tensor, a function from a tensor to its format's name, or the
path of a recipe file."""


# A tensor's new values are held in memory up to this many bytes, and in a temporary file past it.
_IN_MEMORY = 1 << 30


class Planned(NamedTuple):
    """A tensor of the file ``save`` would write (``plan``)."""

    name: str
    """Its name in the GGUF file: ``blk.0.attn_q.weight``."""
    source: str | None
    """The model's tensor its format is chosen by: ``model.layers.0.self_attn.q_proj.weight``. None where the format is
    not a choice (norms and other small tensors, written F32)."""
    shape: tuple[int, ...]
    format: str
    nbytes: int


def save(
    model: Model | str | os.PathLike[str],
    path: str | os.PathLike[str],
    formats: Formats,
    *,
    change: Callable[[Tensor], Any] | None = None,
    imatrix: str | os.PathLike[str] | None = None,
    metadata: Mapping[str, Any] | None = None,
    file_type: str | None = None,
) -> Path:
    """Writes ``model`` as the GGUF file ``path``, and returns the path.

    ``model`` is a Hugging Face folder opened with ``tensformats.open``, or its path. Tensors that were given new values
    are written with those.

    ``formats`` is one of:

    - a format's name, for every tensor: ``"Q6_K"`` (``FORMATS`` lists them);
    - a function that is given each tensor (a ``tensformats.Tensor``: its name, shape, block and values) and returns its
      format's name. A mixture's experts are written as one tensor, for which it is given the first expert;
    - the path of a recipe file (README.md, "Recipe files").

    Norms and other small tensors stay F32 whatever it says, and a tensor whose rows do not fit a format gets the nearest
    one that does. ``plan`` shows what each will get.

    ``change`` is a function that is given each tensor just before it is written and returns its new values, or None to
    leave it as it is. Nothing is kept once a tensor is written, so this is the way to change a whole model that is
    larger than memory. For a tensor that is itself too large to work on whole, make it a generator that yields some
    rows at a time (``Tensor.parts``).

    ``imatrix`` is an importance matrix file, which makes the low-bit formats better and which some need (IQ2_XXS and
    others). ``metadata`` adds descriptive keys to the file: ``{"general.name": "My model"}``. ``file_type`` is the name programs show
    for the mix as a whole (``"Q4_K_M"``), and changes no tensor; a recipe may give its own.

    The file appears under its name only when it is complete. Raises TenspileError, a ValueError, for what cannot be
    converted: a model that is quantised already, above all, since quantising twice loses more than it should.
    """
    model = _open(model)
    recipe, named = _formats(model, formats)

    folder = None

    def new_values(name: str) -> np.ndarray | str | None:
        # The converter is done with the last tensor's file when it asks for the next one's values.
        nonlocal folder
        tensor = model[name]
        given = change(tensor) if change is not None else None
        if given is None:
            if not tensor.changed:
                return None
            given = tensor.data
        folder = None
        if tensor.size * 4 <= _IN_MEMORY:
            return _files.in_memory(name, tensor.shape, given).reshape(-1).view(np.uint8)
        folder = _files.temporary_folder()
        file_name = os.path.join(folder.name, "values.f32")
        with open(file_name, "wb") as file:
            _files.write(file, name, tensor.shape, given)
        return file_name

    out = Path(path)
    _native.save(
        model.path, out, recipe, named, new_values, None if imatrix is None else Path(imatrix),
        list((metadata or {}).items()), file_type,
    )
    return out


def plan(model: Model | str | os.PathLike[str], formats: Formats) -> list[Planned]:
    """Every tensor of the file ``save`` would write, with its format and size. Nothing is written.

    >>> planned = tenspile.plan(model, choose)
    >>> sum(t.nbytes for t in planned) / 1e9        # the size of the weights, in GB
    """
    model = _open(model)
    recipe, named = _formats(model, formats)
    sources = {name: source for name, source, _shape, _stored in _native.choices(model.path)}
    return [
        Planned(name, sources.get(name), tuple(shape), format, nbytes)
        for name, shape, format, nbytes in _native.plan(model.path, recipe, named)
    ]


def _open(model: Model | str | os.PathLike[str]) -> Model:
    """``model`` opened, if it is a path; refused if it is not a Hugging Face folder."""
    if not isinstance(model, Model):
        model = tensformats.open(model)
    if model.kind == "gguf":
        raise TenspileError(
            f"{model.path} is a GGUF file, already converted: save from the model's original Hugging Face folder"
        )
    if model.kind != "huggingface":
        raise TenspileError(
            f"{model.path} is a file of weights alone: save from the folder it is in, which has the model's settings "
            "and tokenizer"
        )
    return model


def _formats(model: Model, formats: Formats) -> tuple[str | None, dict[str, str] | None]:
    """``formats`` as the compiled half takes them: a recipe's text, or a format for each GGUF name."""
    if isinstance(formats, str) and formats.upper() in FORMATS:
        return f"default = {formats.upper()}", None
    if isinstance(formats, os.PathLike) or (isinstance(formats, str) and Path(formats).is_file()):
        return Path(formats).read_text(encoding="utf-8"), None
    if isinstance(formats, str):
        raise TenspileError(
            f"{formats!r} is neither a format (tenspile.FORMATS lists them) nor a recipe file; for a mix of formats, "
            "give a function that returns each tensor's"
        )
    if not callable(formats):
        raise TypeError("formats is a format's name, a function from a tensor to one, or a recipe file's path")
    named = {}
    for name, source, _shape, stored in _native.choices(model.path):
        format = stored if source is None else formats(model[source])
        if not isinstance(format, str):
            raise TypeError(f"the format returned for {source} is {format!r}, not a format's name")
        if format.upper() not in FORMATS:
            raise TenspileError(f"the format returned for {source} is {format!r}, which tenspile.FORMATS does not have")
        named[name] = format
    return None, named
