# type: ignore
from __future__ import annotations

from abc import abstractmethod
from typing import TYPE_CHECKING, Mapping

import equinox as eqx
import jax.numpy as jnp
from jaxtyping import Array, PyTree

from ._introspect import CountDict
from ._types import ComplexArrayLike, RealScalarLike
from .generator import AbstractGenerator
from .hilbert_spaces.base import AbstractState
from .order import Order

if TYPE_CHECKING:
    from .control import ControlInput

type Carry = tuple[AbstractState, PyTree]


class AbstractTimeStepper(eqx.Module):
    @abstractmethod
    def initialize(self, y0: AbstractState) -> Carry:
        pass

    @abstractmethod
    def propagate_step(
        self,
        gen: AbstractGenerator,
        t: RealScalarLike,
        dt: RealScalarLike,
        y: AbstractState,
        u_quad: Mapping[ControlInput, Array],
        aux: PyTree,
    ) -> Carry:
        pass

    @abstractmethod
    def propagate_loop(self):
        pass

    @abstractmethod
    def count_step(self, t: RealScalarLike, dt: RealScalarLike) -> CountDict:
        pass


class CommutatorFreeQuasiMagnus(AbstractTimeStepper):
    num_nodes: eqx.AbstractClassVar[int]
    weights: eqx.AbstractClassVar[ComplexArrayLike]
    order: eqx.AbstractClassVar[Order]

    def initialize(self, y0: AbstractState) -> Carry:
        return y0, None

    def propagate_step(
        self,
        gen: AbstractGenerator,
        t: RealScalarLike,
        dt: RealScalarLike,
        y: AbstractState,
        u_quad: Mapping[ControlInput, Array],
        aux: PyTree,
    ) -> Carry:

        y_next = y
        t_quad, _ = self.quad_rule

        for i in range(self.weights.shape[0]):
            H = gen.quadrature(t + dt * t_quad, self.weights[i], [], u_quad)
            y_next = H.exp((-1j / self.hbar) * dt, y_next)

        return y_next, None

    def count_step(
        self, gen: AbstractGenerator, t: RealScalarLike, dt: RealScalarLike
    ) -> CountDict:
        c = CountDict()
        t_quad, _ = self.quad_rule
        u_quad = {k: jnp.zeros(self.num_nodes) for k in self.op.all_inputs}

        for i in range(self.weights.shape[0]):
            H = gen.quadrature(t + dt * t_quad, self.weights[i], [], u_quad)
            c |= H.exp_count((-1j / self.hbar) * dt)

        return c
