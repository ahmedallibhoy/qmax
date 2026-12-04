from typing import ClassVar

import equinox as eqx
import jax.numpy as jnp
import numpy as np
from jaxtyping import Array

from ._types import ComplexArrayLike
from .order import Order

__all__ = [
    "AbstractTimeStepper",
    "Midpoint",
    "CFET_r4_e2",
    "CFET_r4_e3opt",
    "CFET_r4_e4opt",
    "CFET_r6_e4opt_cplx",
]


def _gl_rule(n):
    x, w = np.polynomial.legendre.leggauss(n)
    return (x + 1) / 2, w / 2


class AbstractTimeStepper(eqx.Module):
    num_nodes: eqx.AbstractClassVar[int]
    weights: eqx.AbstractClassVar[ComplexArrayLike]
    order: eqx.AbstractClassVar[Order]

    @property
    def quad_rule(self) -> tuple[ComplexArrayLike, ComplexArrayLike]:
        return _gl_rule(self.num_nodes)

    def eval_points(self, t_range: Array) -> Array:
        t_quad, _ = self.quad_rule
        t_range = jnp.asarray(t_range)
        dt = t_range[1:] - t_range[:-1]
        return t_range[:-1, None] + dt[:, None] * t_quad[None, :]


class Midpoint(AbstractTimeStepper):
    r"""
    Second order CFET with 1 exponential evaluation, equivalent to
    $U(t, t + dt) \approx \exp(-\frac{i}{\hbar}H(t + \frac{dt}{2})dt)$.
    """

    num_nodes: ClassVar[int] = 1
    order: ClassVar[Order] = Order(2)
    weights: ClassVar[ComplexArrayLike] = np.array([[1.0]])


class CFET_r4_e2(AbstractTimeStepper):
    """
    4th-order commutator-free CFET with 2 exponential evaluations

    ??? cite "References"

        1. M. Thalhammer, "A fourth-order commutator-free exponential integrator for
            nonautonomous differential equations," SIAM J. Numer. Anal., vol. 44,
            no. 2, pp. 851-864, 2006.
    """

    num_nodes: ClassVar[int] = 2
    order: ClassVar[Order] = Order(4)
    weights: ClassVar[ComplexArrayLike] = np.array(
        [
            [0.25 + (3.0**0.5) / 6, 0.25 - (3.0**0.5) / 6],
            [0.25 - (3.0**0.5) / 6, 0.25 + (3.0**0.5) / 6],
        ]
    )


class CFET_r4_e3opt(AbstractTimeStepper):
    """
    Optimized 4th-order CFET with 3 exponential evaluations

    ??? cite "References"

        1. A. Alvermann and H. Fehske, "High-order commutator-free exponential
            time-propagation of driven quantum systems," J. Comput. Phys., vol. 230,
            no. 15, pp. 5930-5956, 2011.
    """

    num_nodes: ClassVar[int] = 3
    order: ClassVar[Order] = Order(4)
    weights: ClassVar[ComplexArrayLike] = np.array(
        [
            [0.3025568331880237, -0.03333333333333335, 0.00577650014530972],
            [-0.03055555555555558, 0.5111111111111112, -0.03055555555555558],
            [0.00577650014530972, -0.03333333333333335, 0.3025568331880237],
        ]
    )


class CFET_r4_e4opt(AbstractTimeStepper):
    """
    Optimized 4th-order CFET with 4 exponential evaluations

    ??? cite "References"

        1. S. Blanes, F. Casas, and M. Thalhammer, "High-order commutator-free
            quasi-Magnus exponential integrators for non-autonomous linear evolution
            equations," Comput. Phys. Commun., vol. 220, pp. 243-262, 2017.
    """

    num_nodes: ClassVar[int] = 3
    order: ClassVar[Order] = Order(4)
    weights: ClassVar[ComplexArrayLike] = np.array(
        [
            [0.2463347584748155, -0.0469610812011527, 0.0119511881315244],
            [0.0622500005170514, 0.2691833034233750, -0.0427581693456134],
            [-0.0427581693456134, 0.2691833034233750, 0.0622500005170514],
            [0.0119511881315244, -0.0469610812011527, 0.2463347584748155],
        ]
    )


class CFET_r6_e4opt_cplx(AbstractTimeStepper):
    """
    Optimized 6th-order CFET with complex coefficients and 4 exponential evaluations

    ??? cite "References"

        1. S. Blanes, F. Casas, and M. Thalhammer, "High-order commutator-free
            quasi-Magnus exponential integrators for non-autonomous linear evolution
            equations," Comput. Phys. Commun., vol. 220, pp. 243-262, 2017.
    """

    num_nodes: ClassVar[int] = 3
    order: ClassVar[Order] = Order(6)
    weights: ClassVar[ComplexArrayLike] = np.array(
        [
            [
                0.245985577298764294 + 0.038734389227164527j,
                -0.046806149832548937 + 0.012442141491185027j,
                0.010894359342569201 - 0.004575808769067271j,
            ],
            [
                0.062868370946917202 - 0.048761268117765233j,
                0.269028372054771159 - 0.012442141491185027j,
                -0.041970529810472921 + 0.014602687659667977j,
            ],
            [
                -0.041970529810472921 + 0.014602687659667977j,
                0.269028372054771159 - 0.012442141491185027j,
                0.062868370946917202 - 0.048761268117765233j,
            ],
            [
                0.010894359342569201 - 0.004575808769067271j,
                -0.046806149832548937 + 0.012442141491185027j,
                0.245985577298764294 + 0.038734389227164527j,
            ],
        ]
    )
