from __future__ import annotations

from abc import abstractmethod
from typing import TYPE_CHECKING, Mapping

import equinox as eqx
from jaxtyping import Array, PyTree

from ._introspect import CountDict
from ._types import RealScalarLike
from .hilbert_space import AbstractState

if TYPE_CHECKING:
    from .control import ControlInput


class AbstractTimeStepper(eqx.Module):
    @abstractmethod
    def initialize(self):
        pass

    @abstractmethod
    def propagate_step(
        self,
        t: RealScalarLike,
        dt: RealScalarLike,
        y: AbstractState,
        u_quad: Mapping[ControlInput, Array],
        aux: PyTree,
    ) -> tuple[AbstractState, PyTree]:
        pass

    @abstractmethod
    def count_step(self, t: RealScalarLike, dt: RealScalarLike) -> CountDict:
        pass
