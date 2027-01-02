from __future__ import annotations

from functools import reduce
from typing import Any, Callable, Iterable, Mapping

import equinox as eqx
import jax.numpy as jnp
from jaxtyping import Array

from ._types import ComplexArrayLike, ComplexScalarLike, RealArrayLike
from .control import ControlInput
from .direct_product import DirectPower, DirectProductState
from .generator import AbstractGenerator
from .hilbert_spaces.base import AbstractState
from .hilbert_spaces.spatial_discretization import SpatiallyDiscretizedState
from .operator import Operator


def to_quadrature[S: AbstractState[Any]](fn: Callable[[S], Operator[S]], weights, y_nodes):
    return reduce(
        lambda a, b: a + b,
        [w * fn(y) for w, y in zip(weights, y_nodes)],
    )


class GinzburgLandauNonlinearity[S: SpatiallyDiscretizedState[Any]](AbstractGenerator[S]):
    def quadrature(
        self,
        t_quad: ComplexArrayLike,
        weights: ComplexArrayLike,
        y_nodes: Iterable[S],
        u_nodes: Mapping[ControlInput, RealArrayLike],
    ) -> Operator[S]:

        return to_quadrature(
            lambda y: y.hilbert_space.potential_energy(potential_values=jnp.abs(y.values) ** 2),
            weights,
            y_nodes,
        )

    def flow(self, dt: ComplexScalarLike, y: S) -> S:
        vals = y.values
        hbar = self.domain.hbar
        return y.hilbert_space.from_values(jnp.exp(-1j / hbar * dt * jnp.abs(vals) ** 2) * vals)

    @property
    def has_flow(self) -> bool:
        return True


class KuramotoLoheCoupling[S: DirectProductState[Any]](AbstractGenerator[S]):
    domain: DirectPower[S] = eqx.field(static=True)
    adj: Array = eqx.field(converter=jnp.asarray)

    def quadrature(
        self,
        t_quad: ComplexArrayLike,
        weights: ComplexArrayLike,
        y_nodes: Iterable[S],
        u_nodes: Mapping[ControlInput, RealArrayLike],
    ) -> Operator[S]:

        hs, fs = self.domain, self.domain.factorspace
        Y = fs.stack([hs.to_batch(y) for y in y_nodes], axis=1)
        mean_field = fs.from_coeffs(jnp.einsum("nm,mkd->nkd", self.adj, Y.coeffs))

        W = jnp.diag(weights)
        coeffs = 0.5j * hs.hbar * jnp.block([[jnp.zeros_like(W), W], [-W, jnp.zeros_like(W)]])

        def block(mean_field_i, Y_i):
            return fs.low_rank_operator(fs.concatenate([mean_field_i, Y_i]), coeffs)

        batched_op = eqx.filter_vmap(block)(mean_field, Y)
        return hs.batched_block_diagonal_operator(batched_op)
