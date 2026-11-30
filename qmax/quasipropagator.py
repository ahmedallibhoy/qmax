from math import ceil
from typing import Iterable, Optional

import equinox as eqx
import jax.numpy as jnp
import tqdm
from jax.experimental import io_callback
from jaxtyping import Array

from ._types import RealScalarLike
from .adjoint import AbstractAdjoint, ReversibleAdjoint
from .control import AbstractControl
from .hilbert_space import AbstractHilbertSpace, AbstractState
from .propagator import (
    CostFunction,
    PropagateResult,
    SaveFunction,
    TerminalCostFunction,
    _no_cost,
    _no_term_cost,
    _save_y,
)
from .quasioperator import AbstractQuasiOperator, QuasiOperatorLike, StateIndependentQuasiOperator


class QuasiPropagator(eqx.Module):
    op: AbstractQuasiOperator
    t0: float = eqx.field(static=True, converter=float)
    t1: float = eqx.field(static=True, converter=float)
    num_steps: int = eqx.field(static=True)

    def __init__(
        self,
        op: QuasiOperatorLike,
        t0: RealScalarLike,
        t1: RealScalarLike,
        *,
        num_steps: Optional[int] = None,
        dt_max: Optional[RealScalarLike] = None,
    ):

        self.t0 = float(t0)
        self.t1 = float(t1)

        if dt_max is not None and num_steps is not None:
            raise ValueError("Only one of dt_max or num_steps may not be None")

        if num_steps is not None:
            self.num_steps = num_steps
        elif dt_max is not None:
            self.num_steps = ceil((t1 - t0) / dt_max)
        else:
            self.num_steps = 1

        if not isinstance(op, AbstractQuasiOperator):
            op = StateIndependentQuasiOperator(op)

        self.op = op

    @property
    def dt(self) -> float:
        return (self.t1 - self.t0) / self.num_steps

    @property
    def hbar(self) -> float:
        return self.domain.hbar

    @property
    def domain(self) -> AbstractHilbertSpace:
        return self.op.domain

    @property
    def ts(self) -> Array:
        return jnp.linspace(self.t0, self.t1, self.num_steps + 1)

    def propagate_step(
        self, t: RealScalarLike, dt: RealScalarLike, y: AbstractState, u_quad: Array
    ) -> AbstractState:

        if self.op.has_flow:
            return self.op.flow(-1j / self.hbar * dt, y)

        H0 = self.op(t, y)
        y01 = H0.exp(-1j / self.hbar * dt / 2, y)
        H1 = self.op(t + dt / 2, y01)
        y_next = H1.exp(-1j / self.hbar * dt, y)
        return y_next

    def propagate(
        self,
        y0: AbstractState,
        controls: Iterable[AbstractControl] = (),
        *,
        running_cost_fn: CostFunction = _no_cost,
        terminal_cost_fn: TerminalCostFunction = _no_term_cost,
        save_fn: SaveFunction = _save_y,
        save_every: Optional[int] = None,
        progressbar: bool = False,
        adjoint: AbstractAdjoint = ReversibleAdjoint(),
    ) -> PropagateResult:

        if save_every is None:
            save_every = self.num_steps

        if not self.num_steps % save_every == 0:
            raise ValueError(
                f"num_steps={self.num_steps} is not divisible by save_every={save_every}"
            )

        controls = tuple(controls)

        # if len(controls) != self.op.num_controls:
        #    raise ValueError(
        #        f"Expected {self.op.num_controls} controls but received {len(controls)}"
        #    )

        us = jnp.zeros((self.num_steps + 1, 0))
        u_quads = jnp.zeros((self.num_steps, 0, 0))

        if progressbar:
            BAR = (
                "Propagating: {percentage:3.0f}%|{bar}| {n_fmt}/{total_fmt} "
                "[{rate_fmt}, {elapsed}<{remaining}]"
            )
            tqdm_bar = tqdm.tqdm(
                total=self.num_steps, mininterval=0.2, bar_format=BAR, unit=" steps"
            )

            def update_bar(n):
                tqdm_bar.update(int(n))

            callback = lambda: io_callback(update_bar, None, 1)
        else:
            callback = None

        y1, running_cost, ys = adjoint.propagate_fn(
            (y0, us, u_quads), self, running_cost_fn, save_every, save_fn, callback
        )
        terminal_cost = jnp.asarray(terminal_cost_fn(self.t1, y1))
        total_cost = jnp.asarray(running_cost) + terminal_cost

        if progressbar:
            tqdm_bar.close()  # pyright: ignore[reportPossiblyUnboundVariable]

        return PropagateResult(
            y0, y1, ys, self.ts[::save_every], running_cost, terminal_cost, total_cost
        )
