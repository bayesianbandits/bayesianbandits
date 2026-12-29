"""``state_dict`` files in the safetensors format.

Arrays are stored as tensors and the rest of the state as JSON in the
file's metadata, where ``{"$tensor": name}`` stands for each array.
"""

from __future__ import annotations

import json
import math
import os
import shutil
import tempfile
from typing import Any, Dict, Union

import numpy as np

_FORMAT = "bayesianbandits.state"
_VERSION = "1"
_TENSOR = "$tensor"


def save_state(state: Dict[str, Any], path: Union[str, os.PathLike[str]]) -> None:
    """Write a ``state_dict`` to a safetensors file.

    Requires ``safetensors``: ``pip install bayesianbandits[safetensors]``.

    Parameters
    ----------
    state : dict
        A state from the ``state_dict`` of any agent, estimator or
        pipeline.
    path : str or path-like
        File to write, replaced if it exists.

    Raises
    ------
    TypeError
        If the state holds a value the file could not give back, such as
        a tuple used as an action token.
    ValueError
        If a number outside the arrays is NaN or infinite.

    See Also
    --------
    load_state : Read the file back.

    Examples
    --------
    >>> import os, tempfile
    >>> import numpy as np
    >>> from bayesianbandits import NormalRegressor, load_state, save_state
    >>> model = NormalRegressor(alpha=1.0, beta=1.0)
    >>> model = model.fit(np.eye(2), np.array([1.0, 2.0]))
    >>> with tempfile.TemporaryDirectory() as folder:
    ...     path = os.path.join(folder, "model.safetensors")
    ...     save_state(model.state_dict(), path)
    ...     state = load_state(path)
    >>> restored = NormalRegressor(alpha=1.0, beta=1.0)
    >>> restored.load_state_dict(state)
    >>> restored.predict(np.eye(2))
    array([0.5, 1. ])
    """
    safetensors = _import_safetensors()
    tensors: Dict[str, np.ndarray[Any, Any]] = {}
    encoded = json.dumps(_encode(state, "", tensors))
    metadata = {"format": _FORMAT, "version": _VERSION, "state": encoded}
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
            return file.get_tensor(item[_TENSOR]) if _TENSOR in item else item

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
    """``value`` as JSON data, with its arrays moved into ``tensors``
    under their path in the state."""
    if isinstance(value, np.ndarray):
        # safetensors 0.8.0 writes the buffer as is, whatever its strides
        tensors[name] = np.asarray(value, order="C")
        return {_TENSOR: name}
    prefix = f"{name}." if name else ""
    if isinstance(value, dict):
        # JSON would turn other keys into strings
        if not all(isinstance(key, str) for key in value):
            raise TypeError(f"{name or 'state'} has keys that are not strings.")
        return {k: _encode(v, f"{prefix}{k}", tensors) for k, v in value.items()}
    if isinstance(value, list):
        return [_encode(v, f"{prefix}{i}", tensors) for i, v in enumerate(value)]
    if isinstance(value, np.generic):
        value = value.item()
    if isinstance(value, float) and not math.isfinite(value):
        raise ValueError(f"{name} is {value}, which a state file cannot hold.")
    if value is None or isinstance(value, (bool, int, float, str)):
        return value
    raise TypeError(
        f"{name or 'state'} is a {type(value).__name__}, which a state file "
        "cannot hold."
    )
