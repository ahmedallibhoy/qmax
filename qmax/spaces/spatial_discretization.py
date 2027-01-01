from __future__ import annotations

from abc import abstractmethod
from functools import partial
from typing import Any, Callable, Optional, Sequence

import equinox as eqx
import jax
import jax.numpy as jnp
from jaxtyping import Array, ArrayLike, Scalar

from .._types import ComplexScalarLike
from ..exponentiators.base import AbstractExponentiator
from ..hilbert_space import AbstractHilbertSpace, AbstractState
from ..operator import AbstractHermitianOperator, Operator

__all__ = ["SpatiallyDiscretizedState", "SpatialDiscretization"]

type PotentialFunction = Callable[[Array], Scalar]


def _to_tuple(x, dtype=float) -> tuple:
    if jnp.isscalar(x):
        return (x,)
    return tuple(dtype(s) for s in x)


class SpatiallyDiscretizedState[H: SpatialDiscretization[Any]](AbstractState[H]):
    @property
    @abstractmethod
    def values(self) -> Array:
        pass


class SpatialDiscretization[S: SpatiallyDiscretizedState[Any]](AbstractHilbertSpace[S]):
    state_type: eqx.AbstractClassVar[type[SpatiallyDiscretizedState]]
    endpoint: eqx.AbstractClassVar[bool]

    # To avoid array valued fields which trigger a warning on static hilbert_spaces
    # TODO: I feel like there should be a better workaround for this...
    x0: tuple[float, ...] = eqx.field(converter=_to_tuple)
    x1: tuple[float, ...] = eqx.field(converter=_to_tuple)
    mesh_size: tuple[int, ...] = eqx.field(converter=partial(_to_tuple, dtype=int))

    @abstractmethod
    def from_values(self, values: ArrayLike) -> S:
        pass

    def from_function(self, fn: PotentialFunction) -> S:
        return self.from_values(self.eval(fn))

    def innerp(self, y1: S, y2: S) -> Scalar:
        return jnp.prod(self.dx_range) * jnp.sum(
            jnp.conj(y1.values) * y2.values, axis=self.spatial_axes
        )

    @property
    def spatial_dim(self) -> int:
        return len(self.mesh_size)

    @property
    def spatial_axes(self) -> tuple[int, ...]:
        return tuple(range(-self.spatial_dim, 0))

    def flatten(self, arr_grid: Array):
        return arr_grid.reshape(*arr_grid.shape[: -self.spatial_dim], -1)

    def to_grid(self, arr: Array, sizes: Optional[tuple[int, ...]] = None):
        if sizes is None:
            sizes = self.mesh_size
        return arr.reshape(*arr.shape[:-1], *sizes)

    @staticmethod
    def grid_vectors(per_axis: Sequence[Array]) -> Array:
        """
        Given a list of scalars for each axis, returns all vectors in the
        cartesian product of the lists.
        """
        grid = jnp.stack(jnp.meshgrid(*per_axis, indexing="ij"), axis=-1)
        return grid.reshape(-1, len(per_axis))

    @property
    def x_ranges(self) -> tuple[Array, ...]:
        return tuple(
            jnp.linspace(self.x0[i], self.x1[i], self.mesh_size[i], endpoint=self.endpoint)
            for i in range(self.spatial_dim)
        )

    @property
    def x_range(self) -> Array:
        if self.spatial_dim == 1:
            return jnp.linspace(self.x0[0], self.x1[0], self.mesh_size[0], endpoint=self.endpoint)
        raise Exception(
            f"x_range only supported on 1d spatial discretizations but "
            f"dim={self.spatial_dim}, did you mean x_ranges?"
        )

    @property
    def x_meshgrid(self) -> tuple[Array, ...]:
        return jnp.meshgrid(*self.x_ranges, indexing="ij")

    @property
    def points(self) -> Array:
        if self.spatial_dim == 1:
            return self.x_range

        return self.grid_vectors(self.x_ranges)

    def eval(self, fn: PotentialFunction) -> Array:
        return self.to_grid(jax.vmap(fn)(self.points))

    @property
    def dx_range(self) -> Array:
        if self.endpoint:
            sizes = jnp.array(self.mesh_size) - 1
        else:
            sizes = jnp.array(self.mesh_size)

        return (jnp.array(self.x1) - jnp.array(self.x0)) / sizes

    # These factories are not abstract properties since intermediate classes
    # like _FiniteDifference1D need to be instantiable without overrides

    @property
    def potential_type(self) -> type[AbstractPotentialEnergy]:
        raise NotImplementedError

    def laplacian(self, **kwargs) -> Operator[S]:
        raise NotImplementedError

    def potential_energy(
        self,
        *,
        potential_fn: Callable | None = None,
        potential_values: ArrayLike | None = None,
        **kwargs,
    ) -> Operator[S]:
        return self.potential_type(
            self, potential_fn=potential_fn, potential_values=potential_values, **kwargs
        )

    def position(self, axis: int = 0, *, name: str | None = None, **kwargs) -> Operator[S]:
        if name is None:
            name = "Position" if self.spatial_dim == 1 else f"Position(axis={axis})"

        return self.potential_energy(potential_values=self.x_meshgrid[axis], name=name, **kwargs)

    def momentum(self, axis: int, **kwargs) -> Operator[S]:
        raise NotImplementedError


class AbstractPotentialEnergy[S: SpatiallyDiscretizedState[Any]](AbstractHermitianOperator[S]):
    domain: SpatialDiscretization[S] = eqx.field(static=True)
    values: Array

    def __init__(
        self,
        domain: SpatialDiscretization,
        *,
        potential_fn: Callable | None = None,
        potential_values: ArrayLike | None = None,
        exponentiator: AbstractExponentiator | None = None,
        name: str | None = None,
    ):
        self.domain = domain
        self.name = name

        if exponentiator is not None:
            self.exponentiator = exponentiator

        if potential_fn is None and potential_values is None:
            raise ValueError("Either potential_fntion or potential_values must be provided")

        if potential_fn is not None and potential_values is not None:
            raise ValueError("Only one of potential_fntion or potential_values can be provided")

        if potential_fn is not None:
            self.values = self.domain.eval(potential_fn)
        else:
            self.values = potential_values  # pyright: ignore

    def action(self, y: S) -> S:
        return self.domain.from_values(self.values * y.values)

    def exp_action(self, h: ComplexScalarLike, y: S) -> S:
        return self.domain.from_values(jnp.exp(h * self.values) * y.values)

    def _solve(self, b: S, scale: ComplexScalarLike = -1.0, shift: ComplexScalarLike = 0.0) -> S:
        return self.domain.from_values(b.values / (scale * self.values + shift))

    @property
    def spectral_bounds(self) -> Array:
        return jnp.array([jnp.min(self.values), jnp.max(self.values)])
