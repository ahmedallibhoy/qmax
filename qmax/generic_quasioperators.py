from __future__ import annotations

from functools import reduce
from typing import Any, Iterable, Mapping

import jax.numpy as jnp

from ._types import ComplexArrayLike, ComplexScalarLike, RealArrayLike
from .control import ControlInput
from .generator import AbstractGenerator
from .operator import Operator
from .spaces.spatial_discretization import SpatiallyDiscretizedState


class GinzburgLandauNonlinearity[S: SpatiallyDiscretizedState[Any]](AbstractGenerator[S]):
    def quadrature(
        self,
        t_quad: ComplexArrayLike,
        weights: ComplexArrayLike,
        y_nodes: Iterable[S],
        u_nodes: Mapping[ControlInput, RealArrayLike],
    ) -> Operator[S]:

        return reduce(
            lambda a, b: a + b,
            [
                w * y.hilbert_space.potential_energy(potential_values=jnp.abs(y.values) ** 2)
                for w, y in zip(weights, y_nodes)
            ],
        )

    def flow(self, dt: ComplexScalarLike, y: S) -> S:
        vals = y.values
        hbar = self.domain.hbar
        return y.hilbert_space.from_values(jnp.exp(-1j / hbar * dt * jnp.abs(vals) ** 2) * vals)

    @property
    def has_flow(self) -> bool:
        return True
