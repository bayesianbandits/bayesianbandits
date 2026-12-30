"""What :func:`~bayesianbandits.save_state` adds to a ``state_dict`` so that
a reader without this library can draw from the model.

:func:`serving_state` mirrors the state: one block per learner, in an
agent's ``arms`` or ``learner``. Each block carries a version ``v``. A
learner whose draws are its own, such as a subclass that overrides
``sample``, has ``None`` and cannot be served. One behind the steps of a
``LearnerPipeline`` has ``steps`` true: the steps are not in the file, and
the block is for rows they have transformed.

For the Dirichlet and Gamma families the state is enough and the block
holds nothing else. A Gaussian block describes the weights ``w``:

- ``features``: the features with a row in the factor, in row order;
- ``mean``: their posterior means, in the same order;
- ``factor``: the CSC lower triangle ``L``, each column's rows ascending
  from the diagonal, with ``L Lᵀ`` their precision in row order. Entries
  that cancelled to zero may be missing, so follow the stored entries to
  find which rows depend on which, not an elimination tree;
- ``rest``: the one ``mean`` and ``precision`` every other feature has,
  independently, or ``None`` when there are no others;
- ``width``: the number of features, or ``None`` for a model that was
  never fitted and takes any number;
- ``noise``: ``a`` and ``b`` for unknown noise variance, else ``None``;
- ``link``: ``identity``, ``logit`` or ``log``, whose inverse is ``exp``
  of its argument clipped to ±700.

A draw is ``w[features] = mean + sqrt(c) L⁻ᵀ z`` with standard normal
``z``, and ``rest.mean + sqrt(c / rest.precision) z`` for another feature.
``c`` is 1, or with ``noise`` ``(b / a) (2a / g)`` for one ``g`` from a
chi-square with ``2a`` degrees of freedom per draw of ``w``. A row ``x``
then scores the inverse link of ``x · w``.
"""

from __future__ import annotations

from typing import Any, Dict, Optional

import numpy as np
from numpy.typing import NDArray
from scipy.linalg import LinAlgError
from scipy.sparse import csc_array

from ._sparse_bayesian_linear_regression import (
    _principal_block,
    create_sparse_factor,
    trivial_columns,
)
from ._state import csc_state, index_dtype, versioned

SERVING_VERSION = 1

# a class or a model that overrides one of these draws in its own way
_DRAWS = {"sample", "sample_marginal", "sample_reward_space"}


def serving_state(model: Any) -> Optional[Dict[str, Any]]:
    """The serving block of a learner, or those of an agent's learners."""
    if not _DRAWS.isdisjoint(getattr(model, "__dict__", ())):
        return None
    for klass in type(model).__mro__:
        if "_serving_state" in vars(klass):
            state: Optional[Dict[str, Any]] = model._serving_state()
            return state
        if not _DRAWS.isdisjoint(vars(klass)):
            break
    return None


def gaussian_block(
    mean: NDArray[np.float64],
    precision: csc_array,
    *,
    width: Optional[int],
    link: str,
) -> Dict[str, Any]:
    """The Gaussian block above, without its noise."""
    trivial = trivial_columns(precision)
    kept = np.ones(mean.size, dtype=bool)
    rest = None
    if trivial.size:
        # (mean, precision) pairs as complex numbers, which sort faster
        pairs = mean[trivial] + 1j * precision.data[precision.indptr[trivial]]
        distinct, counts = np.unique(pairs, return_counts=True)
        shared = distinct[counts.argmax()]
        kept[trivial[pairs == shared]] = False
        rest = {"mean": float(shared.real), "precision": float(shared.imag)}
    features = np.flatnonzero(kept)
    L = csc_array((0, 0), dtype=np.float64)
    if features.size:
        factor = create_sparse_factor(_principal_block(precision, features))
        L = factor.get_L_csc()
        # SuperLU factors an indefinite matrix without complaint
        if not np.isfinite(L.data).all():
            raise LinAlgError("The posterior precision is not positive definite.")
        features = features[factor.row_features()]
    return versioned(
        SERVING_VERSION,
        link=link,
        width=width,
        features=features.astype(index_dtype(mean.size)),
        mean=mean[features],
        factor=csc_state(L),
        rest=rest,
        noise=None,
    )
