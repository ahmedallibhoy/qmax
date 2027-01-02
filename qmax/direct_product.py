from abc import abstractmethod
from functools import reduce
from typing import Any, ClassVar, Iterable, Sequence

import equinox as eqx
import jax
import jax.numpy as jnp
from jaxtyping import Array, ArrayLike, Scalar

from ._introspect import Count, CountDictKey, InterfaceCount
from ._types import ComplexScalarLike
from .exponentiators.base import (
    AbstractExponentiator,
    DelegatingExponentiator,
    NoExponentiator,
)
from .hilbert_spaces.base import AbstractHilbertSpace, AbstractState
from .operator import IncompatibleDomainError, Operator
from .order import EXACT, Order
from .utils import over_batch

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
        return (1.0 / self.num_factors) * jnp.sum(
            jnp.array([y1.factor(idx) @ y2.factor(idx) for idx in range(self.num_factors)]), axis=0
        )

    def block_diagonal_operator(
        self, op_list: Iterable[Operator], **kwargs
    ) -> AbstractDirectProductOperator[S]:

        return BlockDiagonalOperator(self, children=tuple(op_list), **kwargs)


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

    def to_batch(self, y: S) -> AbstractState:
        coeffs = y.coeffs.reshape(*y.shape, self.num_factors, self.factorspace.dim)
        return self.factorspace.from_coeffs(coeffs)

    def from_batch(self, y: AbstractState) -> S:
        if y.hilbert_space != self.factorspace:
            raise ValueError(
                f"Expected a batch of states on {self.factorspace} but received "
                f"states on {y.hilbert_space}"
            )
        return self.from_coeffs(y.coeffs.reshape(*y.shape[:-1], self.dim))

    def batched_block_diagonal_operator(
        self, batched_op: Operator, **kwargs
    ) -> BatchedBlockDiagonalOperator[S]:
        return BatchedBlockDiagonalOperator(self, batched_op, **kwargs)

    def homogeneous_block_diagonal_operator(
        self, op: Operator[Any], **kwargs
    ) -> HomogeneousBlockDiagonalOperator[S]:
        return HomogeneousBlockDiagonalOperator(self, children=(op,), **kwargs)

    def homogeneous_block_operator(
        self,
        diag_op: Operator | None = None,
        offdiag_op: Operator | None = None,
        *,
        adj: ArrayLike | None = None,
        **kwargs,
    ) -> HomogeneousBlockOperator[S]:

        if diag_op is None:
            diag_op = self.factor(0).zero_operator()
        if offdiag_op is None:
            offdiag_op = self.factor(0).identity()

        return HomogeneousBlockOperator(self, diag_op, offdiag_op, adj=adj, **kwargs)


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


class BatchedBlockDiagonalExp[S: DirectProductState[Any]](
    DelegatingExponentiator["BatchedBlockDiagonalOperator[S]", S]
):
    def schedule(
        self, op: BatchedBlockDiagonalOperator[S]
    ) -> Sequence[tuple[int, ComplexScalarLike, int]]:

        return [(0, 1, op.domain.num_factors)]

    @property
    def operator_type(self) -> type[BatchedBlockDiagonalOperator[S]]:
        return BatchedBlockDiagonalOperator

    def exp(self, op: BatchedBlockDiagonalOperator[S], h: ComplexScalarLike, y: S) -> S:
        return op._map_blocks(lambda A, z: A.exp(h, z), y)

    @property
    def order(self) -> Order:
        return EXACT


# TODO: does not support adapt()
class BatchedBlockDiagonalOperator[S: DirectProductState[Any]](AbstractDirectProductOperator[S]):
    domain: DirectPower[S] = eqx.field(static=True)

    def __init__(
        self,
        domain: DirectPower[S],
        batched_op: Operator[Any],
        *,
        exponentiator: AbstractExponentiator = BatchedBlockDiagonalExp(),
        name: str | None = None,
    ):
        self.domain = domain
        self.children = (batched_op,)
        self.exponentiator = exponentiator
        self.name = name

    def __check_init__(self):
        if not isinstance(self.domain, DirectPower):
            raise IncompatibleDomainError(
                f"{type(self).__name__} acts on a direct power but received "
                f"domain of type {type(self.domain).__name__}"
            )

        (batched_op,) = self.children
        if batched_op.domain != self.domain.factorspace:
            raise IncompatibleDomainError(
                f"Factor space is {self.domain.factorspace} but "
                f"diagonal operator acts on {batched_op.domain}"
            )

    def _map_blocks(self, fn, y: S) -> S:
        (batched_op,) = self.children
        hs = self.domain
        single = lambda z: hs.from_batch(eqx.filter_vmap(fn)(batched_op, hs.to_batch(z)))
        return over_batch(single, y)

    def action(self, y: S) -> S:
        return self._map_blocks(lambda A, z: A.action(z), y)

    def adj_action(self, y: S) -> S:
        return self._map_blocks(lambda A, z: A.adj_action(z), y)

    def _solve(self, b: S, scale: ComplexScalarLike = -1.0, shift: ComplexScalarLike = 0.0) -> S:
        return self._map_blocks(lambda A, z: A._solve(z, scale, shift), b)

    def to_matrix(self) -> Array:
        (batched_op,) = self.children
        n, dim = self.domain.num_factors, self.domain.dim
        mats = eqx.filter_vmap(lambda A: A.to_matrix())(batched_op)
        return jnp.einsum("nm,nij->nimj", jnp.eye(n), mats).reshape(dim, dim)

    def adjoint(self) -> Operator[S]:
        (batched_op,) = self.children
        return BatchedBlockDiagonalOperator(
            self.domain, eqx.filter_vmap(lambda A: A.adjoint())(batched_op)
        )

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
        Y = op.domain.to_batch(y)
        return op.domain.from_batch(over_batch(lambda z: A._exp(h, z), Y))

    @property
    def order(self) -> Order:
        return EXACT


class HomogeneousBlockDiagonalOperator[S: DirectProductState[Any]](
    AbstractDirectProductOperator[S]
):
    domain: DirectPower[S] = eqx.field(static=True)
    exponentiator: AbstractExponentiator = eqx.field(
        default=HomogeneousBlockDiagonalExp(), kw_only=True
    )

    def __check_init__(self):
        if not isinstance(self.domain, DirectPower):
            raise IncompatibleDomainError(
                f"{type(self).__name__} acts on a direct power but received "
                f"domain of type {type(self.domain).__name__}"
            )

        (A,) = self.children
        if A.domain != self.domain.factorspace:
            raise IncompatibleDomainError(
                f"Factor space is {self.domain.factorspace} but operand acts on {A.domain}"
            )

    def action(self, y: S) -> S:
        (A,) = self.children
        return self.domain.from_batch(over_batch(A.action, self.domain.to_batch(y)))

    def adj_action(self, y: S) -> S:
        (A,) = self.children
        return self.domain.from_batch(over_batch(A.adj_action, self.domain.to_batch(y)))

    def _solve(self, b: S, scale: ComplexScalarLike = -1.0, shift: ComplexScalarLike = 0.0) -> S:
        (A,) = self.children
        B = self.domain.to_batch(b)
        return self.domain.from_batch(over_batch(lambda z: A._solve(z, scale, shift), B))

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


class HomogeneousBlockOperator[S: DirectProductState[Any]](AbstractDirectProductOperator[S]):
    domain: DirectPower[S] = eqx.field(static=True)
    adj: Array

    def __init__(
        self,
        domain: DirectPower[S],
        diag_op: Operator[Any],
        offdiag_op: Operator[Any],
        *,
        adj: ArrayLike | None = None,
        exponentiator: AbstractExponentiator = NoExponentiator(),
        name: str | None = None,
    ):

        self.domain = domain
        self.children = (diag_op, offdiag_op)

        if adj is None:
            adj = jnp.ones((self.domain.num_factors, self.domain.num_factors))
            adj = adj - jnp.eye(self.domain.num_factors)

        self.adj = jnp.asarray(adj)
        self.exponentiator = exponentiator
        self.name = name

    def __check_init__(self):
        if not isinstance(self.domain, DirectPower):
            raise IncompatibleDomainError(
                f"{type(self).__name__} acts on a direct power but received "
                f"domain of type {type(self.domain).__name__}"
            )

        diag_op, offdiag_op = self.children
        if diag_op.domain != self.domain.factorspace:
            raise IncompatibleDomainError(
                f"Factor space is {self.domain.factorspace} but "
                f"diagonal operator acts on {diag_op.domain}"
            )

        if offdiag_op.domain != self.domain.factorspace:
            raise IncompatibleDomainError(
                f"Factor space is {self.domain.factorspace} but "
                f"offdiagonal operator acts on {offdiag_op.domain}"
            )

    def action(self, y: S) -> S:
        diag_op, offdiag_op = self.children
        Y = self.domain.to_batch(y)
        Z = over_batch(offdiag_op.action, Y)
        coeffs = jnp.einsum("nm,...md->...nd", self.adj, Z.coeffs)
        coupled = self.domain.factorspace.from_coeffs(coeffs)
        return self.domain.from_batch(over_batch(diag_op.action, Y) + coupled)

    def adj_action(self, y: S) -> S:
        diag_op, offdiag_op = self.children
        Y = self.domain.to_batch(y)
        Z = over_batch(offdiag_op.adj_action, Y)
        coeffs = jnp.einsum("nm,...md->...nd", self.adj.conj().T, Z.coeffs)
        coupled = self.domain.factorspace.from_coeffs(coeffs)
        return self.domain.from_batch(over_batch(diag_op.adj_action, Y) + coupled)

    def to_matrix(self) -> Array:
        diag_op, offdiag_op = self.children
        mat_list = [diag_op.to_matrix() for _ in range(self.domain.num_factors)]
        D = jax.scipy.linalg.block_diag(*mat_list)
        X = jnp.kron(self.adj, offdiag_op.to_matrix())
        return D + X

    def adjoint(self) -> Operator[S]:
        diag_op, offdiag_op = self.children
        return HomogeneousBlockOperator(self.domain, diag_op.H, offdiag_op.H, adj=self.adj.conj().T)

    def interface_count(
        self, parent_key: CountDictKey | None = None, child_idx: int | None = None
    ) -> InterfaceCount:

        diag_op, offdiag_op = self.children
        key = self.count_key(parent_key, child_idx)
        c_diag = diag_op.interface_count(key, 0)
        c_offdiag = offdiag_op.interface_count(key, 1)

        return InterfaceCount(
            action=self.domain.num_factors * (c_diag.action | c_offdiag.action),
            adj_action=self.domain.num_factors * (c_diag.adj_action | c_offdiag.adj_action),
            solve={key: Count(solves=1)},
            exp_action=None,
        )


# TODO:
#   1. Block operator
