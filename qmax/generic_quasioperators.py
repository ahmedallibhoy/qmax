from __future__ import annotations

from functools import reduce
from typing import Any, Iterable

import jax.numpy as jnp
from jaxtyping import ScalarLike

from ._types import ComplexArrayLike, ComplexScalarLike
from .operator import Operator
from .quasioperator import AbstractQuasiOperator
from .spaces.spatial_discretization import SpatiallyDiscretizedState


class GinzburgLandauNonlinearity[S: SpatiallyDiscretizedState[Any]](AbstractQuasiOperator[S]):
    def evaluate(self, t: ScalarLike, y: S) -> Operator[S]:
        return y.hilbert_space.potential_energy(potential_values=jnp.abs(y.values) ** 2)

    def quadrature(
        self, t_quad: ComplexArrayLike, weights: ComplexArrayLike, y_nodes: Iterable[S]
    ) -> Operator[S]:

        return reduce(
            lambda a, b: a + b,
            [
                w * y.hilbert_space.potential_energy(potential_values=jnp.abs(y.values) ** 2)
                for w, y in zip(weights, y_nodes)
            ],
        )

    def flow(self, h: ComplexScalarLike, y: S) -> S:
        vals = y.values
        return y.hilbert_space.from_values(jnp.exp(h * jnp.abs(vals) ** 2) * vals)
