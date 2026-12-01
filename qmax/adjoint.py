from __future__ import annotations

from abc import abstractmethod
from functools import partial
from typing import TYPE_CHECKING, Callable, Dict, Optional

import equinox as eqx
import equinox.internal as eqxi
import jax
import jax.numpy as jnp
from jaxtyping import Array, PyTree, Scalar

from ._types import RealScalarLike
from .hilbert_space import AbstractState

if TYPE_CHECKING:
    from .control import ControlInput
    from .propagator import CostFunction, Propagator, SaveFunction

__all__ = ["AbstractAdjoint", "DirectAdjoint", "ReversibleAdjoint", "CheckpointedAdjoint"]


def _index(tree: PyTree, idx) -> PyTree:
    return jax.tree.map(lambda a: a[idx], tree)


def _step(
    carry: tuple[AbstractState, Scalar, Scalar],
    u_next: Dict[ControlInput, Scalar],
    u_quad: Dict[ControlInput, Array],
    t_pair: tuple[Scalar, Scalar],
    U: Propagator,
    running_cost_fn: CostFunction,
    dt: RealScalarLike,
) -> tuple[AbstractState, Scalar, Scalar]:

    y, cost, total = carry
    t, t_next = t_pair
    y_next = U.propagate_step(t, dt, y, u_quad)
    cost_next = running_cost_fn(t_next, y_next, u_next)
    total_next = total + 0.5 * (cost + cost_next) * dt
    return y_next, cost_next, total_next


@eqx.filter_custom_vjp
def _propagate(
    vjp_args: tuple[AbstractState, Dict[ControlInput, Array], Dict[ControlInput, Array]],
    U: Propagator,
    running_cost_fn: CostFunction,
    save_every: int,
    save_fn: SaveFunction,
    callback: Callable,
    *,
    outer_scan_fn=jax.lax.scan,
    inner_scan_fn=jax.lax.scan,
) -> tuple[AbstractState, Scalar, PyTree]:

    y0, us, u_quads = vjp_args
    ts, dt = U.ts, U.dt

    def step(carry, args):
        t_pair, u_pair, u_quad = args
        _, u_next = u_pair
        carry_next = _step(carry, u_next, u_quad, t_pair, U, running_cost_fn, dt)
        if callback is not None:
            callback()
        return carry_next, None

    def loop(carry, args):
        y, _, _ = carry
        (t_starts, _), (u_starts, _), _ = args
        carry, _ = inner_scan_fn(step, carry, args)
        return carry, save_fn(t_starts[0], y, _index(u_starts, 0))

    t0, t1 = ts[0], ts[-1]
    cost0 = running_cost_fn(t0, y0, _index(us, 0))

    num_saves = U.num_steps // save_every
    t_starts = ts[:-1].reshape(-1, save_every)
    t_ends = ts[1:].reshape(-1, save_every)
    u_starts = jax.tree.map(lambda a: a[:-1].reshape(num_saves, save_every), us)
    u_ends = jax.tree.map(lambda a: a[1:].reshape(num_saves, save_every), us)
    u_quads = jax.tree.map(lambda a: a.reshape(num_saves, save_every, *a.shape[1:]), u_quads)

    args = ((t_starts, t_ends), (u_starts, u_ends), u_quads)

    (y1, _, running_cost), ys = outer_scan_fn(loop, (y0, cost0, 0.0), args)

    ys = jax.tree.map(
        lambda a, b: jnp.concatenate([a, jnp.asarray(b)[None]]),
        ys,
        save_fn(t1, y1, _index(us, -1)),
    )

    return y1, running_cost, ys


@_propagate.def_fwd
def _propagate_fwd(_, vjp_args, *args, **kwargs):
    y1, running_cost, ys = _propagate(vjp_args, *args, **kwargs)
    return (y1, running_cost, ys), (y1, running_cost)


@_propagate.def_bwd
def _propagate_bwd(
    res, grad_out, _, vjp_args, U, running_cost_fn, save_every, save_fn, *args, **kwargs
):
    y1, total = res
    g_y1, g_total, g_ys = grad_out
    y0, us, u_quads = vjp_args

    ts, dt = U.ts, U.dt
    t0, t1 = ts[0], ts[-1]

    if not jax.tree.leaves(g_y1):
        g_y1 = y1.hilbert_space.zeros_like(y1)

    if g_total is None:
        g_total = 0.0

    if jax.tree.leaves(g_ys):
        # On forward pass, the last save happens outside the loop
        out, vjp = eqx.filter_vjp(lambda yy, uu: save_fn(t1, yy, uu), y1, _index(us, -1))

        # in case g_save has any leaves that are None
        g_save = eqx.combine(jax.tree.map(lambda a: a[-1], g_ys), jax.tree.map(jnp.zeros_like, out))

        # gradient of last save
        g_y1_step, g_u1_save = vjp(g_save)
        g_y1 = g_y1 + g_y1_step

    def bwd_step(bwd_carry, args):
        carry_next, g_carry_next = bwd_carry
        t_pair, u_pair, u_quad_next = args
        u, u_next = u_pair

        u_quad_rev = jax.tree.map(lambda a: a[::-1], u_quad_next)
        carry = _step(carry_next, u, u_quad_rev, t_pair[::-1], U, running_cost_fn, -dt)

        _, vjp = eqx.filter_vjp(
            lambda c, u, u_q: _step(c, u, u_q, t_pair, U, running_cost_fn, dt),
            carry,
            u_next,
            u_quad_next,
        )

        g_carry, g_u_next, g_u_quad_next = vjp(g_carry_next)

        return (carry, g_carry), (g_u_next, g_u_quad_next)

    def bwd_loop(bwd_carry, args):
        t_pair, u_pair, u_quad, g_save = args

        (carry, g_carry), (g_us, g_u_quads) = jax.lax.scan(
            bwd_step, bwd_carry, (t_pair, u_pair, u_quad), reverse=True
        )

        y, _, _ = carry
        t_starts, _ = t_pair
        u_starts, _ = u_pair

        out, vjp = eqx.filter_vjp(
            lambda yy, uu: save_fn(t_starts[0], yy, uu), y, _index(u_starts, 0)
        )

        # in case g_save has any leaves that are None
        g_y_step, g_u_save = vjp(eqx.combine(g_save, jax.tree.map(jnp.zeros_like, out)))

        g_y, g_cost, g_total = g_carry
        g_y = g_y + g_y_step

        return (carry, (g_y, g_cost, g_total)), (g_us, g_u_quads, g_u_save)

    cost1 = running_cost_fn(t1, y1, _index(us, -1))

    if not jax.tree.leaves(g_ys):
        # bypass outer loop if we're not differentating with respect to ys

        ((y0, _, _), (g_y0, g_cost0, _)), (g_us, g_u_quads) = jax.lax.scan(
            bwd_step,
            ((y1, cost1, total), (g_y1, 0.0, g_total)),
            ((ts[:-1], ts[1:]), (_index(us, slice(None, -1)), _index(us, slice(1, None))), u_quads),
            reverse=True,
        )
    else:
        init = ((y1, cost1, total), (g_y1, 0.0, g_total))

        num_saves = U.num_steps // save_every
        t_starts = ts[:-1].reshape(-1, save_every)
        t_ends = ts[1:].reshape(-1, save_every)
        u_starts = jax.tree.map(lambda a: a[:-1].reshape(num_saves, save_every), us)
        u_ends = jax.tree.map(lambda a: a[1:].reshape(num_saves, save_every), us)
        u_quads = jax.tree.map(lambda a: a.reshape(num_saves, save_every, *a.shape[1:]), u_quads)

        args = (
            (t_starts, t_ends),
            (u_starts, u_ends),
            u_quads,
            jax.tree.map(lambda a: a[:-1], g_ys),
        )

        ((y0, _, _), (g_y0, g_cost0, _)), (g_us, g_u_quads, g_u_saves) = jax.lax.scan(
            bwd_loop, init, args, reverse=True
        )

        # Flatten stacked outputs of nested loops
        g_us = jax.tree.map(lambda a: a.reshape(U.num_steps, *a.shape[2:]), g_us)
        g_u_quads = jax.tree.map(lambda a: a.reshape(U.num_steps, *a.shape[2:]), g_u_quads)

        # Append last save gradient
        g_u_saves = jax.tree.map(
            lambda a, b: jnp.concatenate([a, b[None]]),
            g_u_saves,
            g_u1_save,  # pyright: ignore[reportPossiblyUnboundVariable]
        )

    # compute gradient of initial cost w.r.t. u0, y0
    _, vjp = eqx.filter_vjp(running_cost_fn, t0, y0, _index(us, 0))
    _, g_y0_step, g_u0 = vjp(g_cost0)
    g_y0 = g_y0 + g_y0_step
    g_us = jax.tree.map(lambda a, b: jnp.concatenate([a[None], b]), g_u0, g_us)

    if jax.tree.leaves(g_ys):
        # Add contribution of save gradients to g_us
        g_us = jax.tree.map(
            lambda a, b: a.at[::save_every].add(b),
            g_us,
            g_u_saves,  # pyright: ignore[reportPossiblyUnboundVariable]
        )

    return g_y0, g_us, g_u_quads


class AbstractAdjoint(eqx.Module):
    @property
    @abstractmethod
    def outer_scan_fn(self) -> Callable:
        pass

    @property
    @abstractmethod
    def inner_scan_fn(self) -> Callable:
        pass

    @property
    @abstractmethod
    def use_custom_vjp(self) -> bool:
        pass

    @property
    def propagate_fn(self) -> Callable:
        if self.use_custom_vjp:
            return partial(
                _propagate, outer_scan_fn=self.outer_scan_fn, inner_scan_fn=self.inner_scan_fn
            )

        return partial(
            _propagate.fn, outer_scan_fn=self.outer_scan_fn, inner_scan_fn=self.inner_scan_fn
        )


class DirectAdjoint(AbstractAdjoint):
    """
    Differentiates directly through the solver while storing every residual. Its fast but
    likely not suitable for high-dimensional systems due to memory use.
    """

    @property
    def outer_scan_fn(self) -> Callable:
        return jax.lax.scan

    @property
    def inner_scan_fn(self) -> Callable:
        return jax.lax.scan

    @property
    def use_custom_vjp(self) -> bool:
        return False


class ReversibleAdjoint(AbstractAdjoint):
    """
    Does not store any residuals and instead reconstructs the trajectory by stepping backward
    through the solver. Slightly slower than `DirectAdjoint` but memory of the adjoint scales
    like O(1). Only supports reverse-mode differentiation.
    """

    @property
    def outer_scan_fn(self) -> Callable:
        return jax.lax.scan

    @property
    def inner_scan_fn(self) -> Callable:
        return jax.lax.scan

    @property
    def use_custom_vjp(self) -> bool:
        return True


class CheckpointedAdjoint(AbstractAdjoint):
    """
    [qmax.Propagator.propagate][] uses two nested loops the propagate a state over the integration
    interval: an outer loop of length `num_steps // save_every` that steps across states recorded
    by the save function, and an inner loop of length `save_every` that steps between saved states.

    `CheckpointAdjoint` uses a binomial checkpointing scheme for both loops and reconstructs
    residuals by recomputing the forward pass from the previous checkpoint. Memory scales
    as O(√`num_steps`) by default, though the number of checkpoints saved by the outer and inner
    loops can be adjusted by setting `outer_checkpoints` and `inner_checkpoints` respectively.
    This method only supports reverse-mode differentiation.
    Likely noticeably slower than `DirectAdjoint`.

    Attributes:
        outer_checkpoints (Optional[int]): number of checkpoints saved by the
            outer loop. If `outer_checkpoints=None`, the adjoint defaults to
            saving the square root of the number of iterations.
        inner_checkpoints (Optional[int]): number of checkpoints saved by the
            inner loop. If `inner_checkpoints=None`, the adjoint defaults to
            saving the square root of the number of iterations.
    """

    outer_checkpoints: Optional[int] = None
    inner_checkpoints: Optional[int] = None

    @property
    def outer_scan_fn(self) -> Callable:
        return partial(eqxi.scan, kind="checkpointed", checkpoints=self.outer_checkpoints)

    @property
    def inner_scan_fn(self) -> Callable:
        return partial(eqxi.scan, kind="checkpointed", checkpoints=self.inner_checkpoints)

    @property
    def use_custom_vjp(self) -> bool:
        return False
