from abc import abstractmethod
from functools import reduce
from typing import Any, Callable, ClassVar, Iterable, Sequence

import equinox as eqx
import jax
import jax.numpy as jnp
from jaxtyping import Array, Scalar

from ._introspect import CountDictKey, InterfaceCount
from ._types import ComplexScalarLike
from .exponentiators.base import AbstractExponentiator, DelegatingExponentiator
from .hilbert_space import AbstractHilbertSpace, AbstractState
from .operator import IncompatibleDomainError, Operator
from .order import EXACT, Order

__all__ = ["DirectProductState", "DirectProduct", "DirectPower"]


class DirectProductState[H: AbstractDirectProductSpace[Any]](AbstractState[H]):
    def factor(self, idx: int) -> AbstractState:
        idx_start = sum(self.hilbert_space.dim_list[:idx])
        idx_end = idx_start + self.hilbert_space[idx].dim
        coeffs = self.coeffs[..., idx_start:idx_end]
        return self.hilbert_space[idx].from_coeffs(coeffs)


class AbstractDirectProductSpace[S: DirectProductState[Any]](AbstractHilbertSpace[S]):
    state_type: ClassVar[type] = DirectProductState

    @abstractmethod
    def factor(self, idx: int) -> AbstractHilbertSpace:
        pass

    @property
    @abstractmethod
    def num_factors(self) -> int:
        pass

    @property
    @abstractmethod
    def dim_list(self) -> list[int]:
        pass

    @property
    def dim(self) -> int:
        return sum(self.dim_list)

    def __getitem__(self, idx: int) -> AbstractHilbertSpace:
        return self.factor(idx)

    def product_state(self, y_list: Iterable[AbstractState]) -> S:
        coeffs = jnp.concatenate([y.coeffs for y in y_list], axis=-1)
        return self.from_coeffs(coeffs)

    def innerp(self, y1: S, y2: S) -> Scalar:
        return jnp.sum(
            jnp.array([y1.factor(idx) @ y2.factor(idx) for idx in range(self.num_factors)]), axis=0
        )

    def block_diagonal_operator(
        self, op_list: Iterable[Operator]
    ) -> AbstractDirectProductOperator[S]:

        op_list = tuple(op_list)
        if len(set(op_list)) == 1:  # TODO: this seems problematic
            return HomogeneousBlockDiagonalOperator(self, children=(op_list[0],))
        return BlockDiagonalOperator(self, children=op_list)


class DirectProduct[S: DirectProductState[Any] = DirectProductState](AbstractDirectProductSpace[S]):
    state_type: ClassVar[type] = DirectProductState
    spaces: tuple[AbstractHilbertSpace, ...]

    def factor(self, idx: int) -> AbstractHilbertSpace:
        return self.spaces[idx]

    @property
    def num_factors(self) -> int:
        return len(self.spaces)

    @property
    def dim_list(self) -> list[int]:
        return [space.dim for space in self.spaces]


class DirectPower[S: DirectProductState[Any] = DirectProductState](AbstractDirectProductSpace[S]):
    state_type: ClassVar[type] = DirectProductState
    factorspace: AbstractHilbertSpace
    power: int

    def factor(self, idx: int) -> AbstractHilbertSpace:
        return self.factorspace

    @property
    def num_factors(self) -> int:
        return self.power

    @property
    def dim_list(self) -> list[int]:
        return [self.factorspace.dim for _ in range(self.power)]


class BlockDiagonalExp[S: DirectProductState[Any]](
    DelegatingExponentiator["BlockDiagonalOperator[S]", S]
):
    def schedule(
        self, op: BlockDiagonalOperator[S]
    ) -> Sequence[tuple[int, ComplexScalarLike, int]]:

        return [(idx, 1, 1) for idx in range(op.domain.num_factors)]

    @property
    def operator_type(self) -> type[BlockDiagonalOperator[S]]:
        return BlockDiagonalOperator

    def exp(self, op: BlockDiagonalOperator[S], h: ComplexScalarLike, y: S) -> S:
        exp_ys = [child_op._exp(h, y.factor(idx)) for idx, child_op in enumerate(op.children)]
        return op.domain.product_state(exp_ys)

    @property
    def order(self) -> Order:
        return EXACT


class AbstractDirectProductOperator[S: DirectProductState[Any]](Operator[S]):
    domain: AbstractDirectProductSpace[S] = eqx.field(static=True)

    def __check_init__(self):
        if not isinstance(self.domain, AbstractDirectProductSpace):
            raise IncompatibleDomainError(
                f"{type(self).__name__} acts on a direct product space but received "
                f"domain of type {type(self.domain).__name__}"
            )


class BlockDiagonalOperator[S: DirectProductState[Any]](AbstractDirectProductOperator[S]):
    exponentiator: AbstractExponentiator = eqx.field(default=BlockDiagonalExp(), kw_only=True)

    def __check_init__(self):
        if len(self.children) != self.domain.num_factors:
            raise ValueError(
                f"Received {len(self.children)} operators but "
                f"{self.domain} has {self.domain.num_factors} factors"
            )

        for idx in range(self.domain.num_factors):
            if self.children[idx].domain != self.domain[idx]:
                raise IncompatibleDomainError(
                    f"Domain at index {idx} is {self.domain[idx]} but "
                    f"operand at index {idx} acts on {self.children[idx].domain}"
                )

    def action(self, y: S) -> S:
        y_list = [op.action(y.factor(idx)) for idx, op in enumerate(self.children)]
        return self.domain.product_state(y_list)

    def adj_action(self, y: S) -> S:
        y_list = [op.adj_action(y.factor(idx)) for idx, op in enumerate(self.children)]
        return self.domain.product_state(y_list)

    def _solve(self, b: S, scale: ComplexScalarLike = -1.0, shift: ComplexScalarLike = 0.0) -> S:
        y_list = [op._solve(b.factor(idx), scale, shift) for idx, op in enumerate(self.children)]
        return self.domain.product_state(y_list)

    @property
    def spectral_bounds(self) -> Array:
        bounds = jnp.stack([op.spectral_bounds for op in self.children])
        return jnp.array([jnp.min(bounds), jnp.max(bounds)])

    def to_matrix(self) -> Array:
        mat_list = [op.to_matrix() for op in self.children]
        return jax.scipy.linalg.block_diag(*mat_list)

    def adjoint(self) -> Operator[S]:
        return self.domain.block_diagonal_operator([op.adjoint() for op in self.children])

    def interface_count(
        self, parent_key: CountDictKey | None = None, child_idx: int | None = None
    ) -> InterfaceCount:

        key = self.count_key(parent_key, child_idx)
        c_list = [op.interface_count(key, idx) for idx, op in enumerate(self.children)]

        return InterfaceCount(
            action=reduce(lambda a, b: a | b, [c.action for c in c_list]),
            adj_action=reduce(lambda a, b: a | b, [c.adj_action for c in c_list]),
            solve=reduce(lambda a, b: a | b, [c.solve for c in c_list]),
            exp_action=None,
        )


def apply_along_batch(fn: Callable[[AbstractState], AbstractState], y: DirectProductState):
    hs = y.hilbert_space
    fs = hs.factor(0)

    vmap_fn = lambda c: fn(fs.from_coeffs(c)).coeffs

    coeffs_in = y.coeffs.reshape(*y.coeffs.shape[:-1], hs.num_factors, fs.dim)
    coeffs_out = jax.vmap(vmap_fn, in_axes=-2, out_axes=-2)(coeffs_in)
    coeffs_out = coeffs_out.reshape(*coeffs_out.shape[:-2], hs.dim)

    return hs.from_coeffs(coeffs_out)


class HomogeneousBlockDiagonalExp[S: DirectProductState[Any]](
    DelegatingExponentiator["HomogeneousBlockDiagonalOperator[S]", S]
):
    def schedule(
        self, op: HomogeneousBlockDiagonalOperator[S]
    ) -> Sequence[tuple[int, ComplexScalarLike, int]]:

        return [(0, 1, op.domain.num_factors)]

    @property
    def operator_type(self) -> type[HomogeneousBlockDiagonalOperator[S]]:
        return HomogeneousBlockDiagonalOperator

    def exp(self, op: HomogeneousBlockDiagonalOperator[S], h: ComplexScalarLike, y: S) -> S:
        (A,) = op.children
        return apply_along_batch(lambda z: A._exp(h, z), y)

    @property
    def order(self) -> Order:
        return EXACT


class HomogeneousBlockDiagonalOperator[S: DirectProductState[Any]](
    AbstractDirectProductOperator[S]
):
    exponentiator: AbstractExponentiator = eqx.field(
        default=HomogeneousBlockDiagonalExp(), kw_only=True
    )

    def __check_init__(self):
        for idx in range(self.domain.num_factors):
            if self.children[0].domain != self.domain[idx]:
                raise IncompatibleDomainError(
                    f"Domain at index {idx} is {self.domain[idx]} but "
                    f"operand at index {idx} acts on {self.children[0].domain}"
                )

    def action(self, y: S) -> S:
        (A,) = self.children
        return apply_along_batch(lambda z: A.action(z), y)

    def adj_action(self, y: S) -> S:
        (A,) = self.children
        return apply_along_batch(lambda z: A.adj_action(z), y)

    def _solve(self, b: S, scale: ComplexScalarLike = -1.0, shift: ComplexScalarLike = 0.0) -> S:
        (A,) = self.children
        return apply_along_batch(
            lambda z: A._solve(z, scale, shift),
            b,
        )

    @property
    def spectral_bounds(self) -> Array:
        (A,) = self.children
        return A.spectral_bounds

    def to_matrix(self) -> Array:
        (A,) = self.children
        mat_list = [A.to_matrix() for _ in range(self.domain.num_factors)]
        return jax.scipy.linalg.block_diag(*mat_list)

    def adjoint(self) -> Operator[S]:
        (A,) = self.children
        return HomogeneousBlockDiagonalOperator(self.domain, children=(A.adjoint(),))

    def interface_count(
        self, parent_key: CountDictKey | None = None, child_idx: int | None = None
    ) -> InterfaceCount:

        (A,) = self.children
        key = self.count_key(parent_key, child_idx)
        c = A.interface_count(key, 0)

        return InterfaceCount(
            action=self.domain.num_factors * c.action,
            adj_action=self.domain.num_factors * c.adj_action,
            solve=self.domain.num_factors * c.solve,
            exp_action=None,
        )


# TODO:
#   1. Block operator
#   2. Homogenous block operator
