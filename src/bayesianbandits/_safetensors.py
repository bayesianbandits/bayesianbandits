"""Model files in the safetensors format.

The metadata holds two JSON texts: ``state``, the model's ``state_dict``,
and ``serving``, what drawing from it takes besides (see :mod:`_serving`).
Arrays are stored as tensors, with ``{"$tensor": name}`` in their place,
and ``{"$float": "-inf"}`` stands for a number JSON lacks.
"""

from __future__ import annotations

import json
import math
import os
import shutil
import tempfile
from collections.abc import Mapping
from typing import Any, Dict, Protocol, Union

import numpy as np

from ._serving import serving_state

_FORMAT = "bayesianbandits.state"
_VERSION = "1"
_TENSOR = "$tensor"
_FLOAT = "$float"


class HasStateDict(Protocol):
    def state_dict(self) -> Dict[str, Any]: ...


def save_state(model: HasStateDict, path: Union[str, os.PathLike[str]]) -> None:
    """Write what a model has learned to a safetensors file.

    The file holds the model's ``state_dict``, and beside it what a
    program without this library needs to draw from the model: chiefly
    the Cholesky factor of each Gaussian posterior's precision.

    Requires ``safetensors``: ``pip install bayesianbandits[safetensors]``.

    Parameters
    ----------
    model : agent, estimator or pipeline
        The model itself, not its ``state_dict()``.
    path : str or path-like
        File to write, replaced if it exists.

    Raises
    ------
    TypeError
        If the state holds a value the file could not give back, such as
        a tuple used as an action token.

    See Also
    --------
    load_state : Read the state back.

    Notes
    -----
    A posterior precision too close to singular to factorize raises the
    error its factorization raises.

    Examples
    --------
    >>> import os, tempfile
    >>> import numpy as np
    >>> from bayesianbandits import NormalRegressor, load_state, save_state
    >>> model = NormalRegressor(alpha=1.0, beta=1.0)
    >>> model = model.fit(np.eye(2), np.array([1.0, 2.0]))
    >>> with tempfile.TemporaryDirectory() as folder:
    ...     path = os.path.join(folder, "model.safetensors")
    ...     save_state(model, path)
    ...     state = load_state(path)
    >>> restored = NormalRegressor(alpha=1.0, beta=1.0)
    >>> restored.load_state_dict(state)
    >>> restored.predict(np.eye(2))
    array([0.5, 1. ])
    """
    if isinstance(model, Mapping):
        raise TypeError("save_state takes the model itself, not its state_dict().")
    safetensors = _import_safetensors()
    tensors: Dict[str, np.ndarray[Any, Any]] = {}
    metadata = {"format": _FORMAT, "version": _VERSION}
    for name, part in (
        ("state", model.state_dict()),
        ("serving", serving_state(model)),
    ):
        metadata[name] = json.dumps(_encode(part, name, tensors))
    path = os.path.realpath(path)
    # a failed write must not cost the old file
    with tempfile.TemporaryDirectory(dir=os.path.dirname(path)) as folder:
        new = os.path.join(folder, "new")
        safetensors.numpy.save_file(tensors, new, metadata=metadata)
        # safetensors 0.8 makes the file private to its owner
        plain = path if os.path.exists(path) else os.path.join(folder, "plain")
        open(plain, "ab").close()
        shutil.copymode(plain, new)
        os.replace(new, path)


def load_state(path: Union[str, os.PathLike[str]]) -> Dict[str, Any]:
    """Read a state written by :func:`save_state`.

    Pass the result to ``load_state_dict`` of an agent, estimator or
    pipeline built the way the original was. Reading a file runs no code
    from it. Requires ``safetensors``:
    ``pip install bayesianbandits[safetensors]``.

    Parameters
    ----------
    path : str or path-like
        File to read.

    Returns
    -------
    state : dict
        The saved state, equal to the ``state_dict`` it was saved from.

    Raises
    ------
    ValueError
        If the file was not written by :func:`save_state`, or by a
        release with another file version.
    """
    safetensors = _import_safetensors()
    with safetensors.safe_open(os.fspath(path), framework="numpy") as file:
        metadata = file.metadata() or {}
        if metadata.get("format") != _FORMAT:
            raise ValueError(f"{path} was not written by save_state.")
        if metadata.get("version") != _VERSION:
            raise ValueError(
                f"{path} is version {metadata.get('version')!r}; this release "
                f"reads version {_VERSION!r}."
            )

        def restore(item: Dict[str, Any]) -> Any:
            if _TENSOR in item:
                return file.get_tensor(item[_TENSOR])
            return float(item[_FLOAT]) if _FLOAT in item else item

        return json.loads(metadata["state"], object_hook=restore)


def _import_safetensors() -> Any:
    try:
        import safetensors.numpy
    except ImportError as error:
        raise ImportError(
            "State files need safetensors: pip install bayesianbandits[safetensors]"
        ) from error
    return safetensors


def _encode(value: Any, name: str, tensors: Dict[str, np.ndarray[Any, Any]]) -> Any:
    """``value``, found at ``name``, as JSON data with its arrays moved
    into ``tensors`` under their own paths."""
    if isinstance(value, np.ndarray):
        # safetensors 0.8.0 writes the buffer as is, whatever its strides
        tensors[name] = np.asarray(value, order="C")
        return {_TENSOR: name}
    if isinstance(value, dict):
        # JSON would turn other keys into strings
        if not all(isinstance(key, str) for key in value):
            raise TypeError(f"{name} has keys that are not strings.")
        return {k: _encode(v, f"{name}.{k}", tensors) for k, v in value.items()}
    if isinstance(value, list):
        return [_encode(v, f"{name}.{i}", tensors) for i, v in enumerate(value)]
    # .item() would make a nanosecond datetime64 an int
    if isinstance(value, np.generic) and value.dtype.kind in "biufU":
        value = value.item()
    if isinstance(value, float) and not math.isfinite(value):
        return {_FLOAT: str(value)}
    if value is None or isinstance(value, (bool, int, float, str)):
        return value
    raise TypeError(
        f"{name} is a {type(value).__name__}, which a state file cannot hold."
    )
