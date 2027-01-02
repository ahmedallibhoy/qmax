from typing import TYPE_CHECKING, Callable

import jax
import jax.numpy as jnp
from jaxtyping import Array, ArrayLike

if TYPE_CHECKING:
    from .hilbert_spaces.base import AbstractState

__all__ = ["zeros_like", "stack", "unstack", "over_batch", "phi1"]


def zeros_like(y: AbstractState) -> AbstractState:
    return y.hilbert_space.from_coeffs(jnp.zeros_like(y.coeffs))


def stack(ys: list[AbstractState]) -> AbstractState:
    return ys[0].hilbert_space.from_coeffs(jnp.stack([y.coeffs for y in ys], axis=0))


def unstack(y: AbstractState) -> tuple[AbstractState, ...]:
    if len(y.coeffs.shape) == 1:
        return (y,)

    return tuple(y.hilbert_space.from_coeffs(y.coeffs[idx]) for idx in range(y.coeffs.shape[0]))


def over_batch(fn: Callable[[AbstractState], AbstractState], y: AbstractState):
    space = y.hilbert_space
    flat = y.coeffs.reshape(-1, y.coeffs.shape[-1])
    out = jax.vmap(lambda c: fn(space.from_coeffs(c)).coeffs)(flat)
    return space.from_coeffs(out.reshape(*y.coeffs.shape[:-1], out.shape[-1]))


def phi1(Z: ArrayLike) -> Array:
    """Computes φ(Z) = (exp(Z) - I) / Z see CFVL:78 and (10.56) in NJH:08"""
    Z = jnp.asarray(Z)
    r = Z.shape[-1]
    zero = jnp.zeros_like(Z)
    augmented = jnp.block([[Z, jnp.eye(r, dtype=Z.dtype)], [zero, zero]])
    return jax.scipy.linalg.expm(augmented)[:r, r:]
