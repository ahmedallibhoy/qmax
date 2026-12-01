# type: ignore
from abc import abstractmethod
from typing import Any, Iterable, Optional, Self, cast

import jax
import jax.numpy as jnp

from ._internal import _overrides, _update_field
from ._types import ComplexArrayLike, ComplexScalarLike, RealScalarLike
from .control import AbstractControl, ConstantControl
from .exponentiators.base import Order, min_order
from .exponentiators.split import AbstractSplitMethod, Strang
from .expression_tree import ExpressionTree, IncompatibleDomainError
from .hilbert_space import AbstractState
from .operator import AddOperator, Operator
from .timevarying_operator import AbstractTimeVaryingOperator, ConstantTimeVaryingOperator

type QuasiOperatorLike[S: AbstractState[Any]] = (
    Operator[S] | AbstractTimeVaryingOperator[S] | AbstractQuasiOperator[S]
)


class AbstractQuasiOperator[S: AbstractState[Any]](ExpressionTree["AbstractQuasiOperator", S]):
    @abstractmethod
    def evaluate(self, t: RealScalarLike, y: S) -> Operator[S]:
        pass

    @abstractmethod
    def quadrature(
        self, t_quad: ComplexArrayLike, weights: ComplexArrayLike, y_nodes: Iterable[S]
    ) -> Operator[S]:
        pass

    def __call__(self, t: RealScalarLike, y: S) -> Operator[S]:
        return self.evaluate(t, y)

    def flow(self, h: ComplexScalarLike, y: S) -> S:
        raise NotImplementedError

    @property
    def has_flow(self) -> bool:
        return _overrides(type(self), "flow", AbstractQuasiOperator)

    @property
    def flow_order(self) -> Order:
        return None

    def __add__(self, other: QuasiOperatorLike[S]) -> AbstractQuasiOperator[S]:
        if isinstance(other, Operator) or isinstance(other, AbstractTimeVaryingOperator):
            other = StateIndependentQuasiOperator(other)

        if not isinstance(other, AbstractQuasiOperator):
            return NotImplemented

        return AddQuasiOperator(self, other)

    def __radd__(self, other: QuasiOperatorLike[S]) -> AbstractQuasiOperator[S]:
        if isinstance(other, Operator) or isinstance(other, AbstractTimeVaryingOperator):
            other = StateIndependentQuasiOperator(other)

        if not isinstance(other, AbstractQuasiOperator):
            return NotImplemented

        return AddQuasiOperator(other, self)

    def __sub__(self, other: QuasiOperatorLike[S]) -> AbstractQuasiOperator[S]:
        return self + (-other)

    def __rsub__(self, other: QuasiOperatorLike[S]) -> AbstractQuasiOperator[S]:
        return (-self) + other

    def __mul__(self, other: RealScalarLike | AbstractControl) -> AbstractQuasiOperator[S]:
        if jnp.isscalar(other):
            other = ConstantControl(other)  # pyright: ignore[reportArgumentType]

        if not isinstance(other, AbstractControl):
            return NotImplemented

        return ScalarMulQuasiOperator(self, other)

    def __rmul__(self, other: RealScalarLike | AbstractControl) -> AbstractQuasiOperator[S]:
        if jnp.isscalar(other):
            other = ConstantControl(other)  # pyright: ignore[reportArgumentType]

        if not isinstance(other, AbstractControl):
            return NotImplemented

        return ScalarMulQuasiOperator(self, other)

    def __truediv__(self, other: RealScalarLike) -> AbstractQuasiOperator[S]:
        if not jnp.isscalar(other):
            return NotImplemented

        return ScalarMulQuasiOperator(self, ConstantControl(1.0 / other))

    def __neg__(self) -> AbstractQuasiOperator[S]:
        return -1.0 * self


class StateIndependentQuasiOperator[S: AbstractState[Any]](AbstractQuasiOperator[S]):
    t_op: AbstractTimeVaryingOperator

    def __init__(self, t_op: Operator[S] | AbstractTimeVaryingOperator[S]):
        if isinstance(t_op, Operator):
            t_op = ConstantTimeVaryingOperator(t_op)

        self.domain = t_op.domain
        self.t_op = t_op

    def evaluate(self, t: RealScalarLike, y: S) -> Operator[S]:
        return self.t_op(t)

    def quadrature(
        self, t_quad: ComplexArrayLike, weights: ComplexArrayLike, y_nodes: Iterable[S]
    ) -> Operator[S]:

        return self.t_op.quadrature(t_quad, weights)

    def flow(self, h: ComplexScalarLike, y: S) -> S:
        if not isinstance(self.t_op, ConstantTimeVaryingOperator):
            raise NotImplementedError

        return self.t_op.op.exp(h, y)

    @property
    def has_flow(self) -> bool:
        return isinstance(self.t_op, ConstantTimeVaryingOperator)

    @property
    def flow_order(self) -> Order:
        return None


class AddQuasiOperator[S: AbstractState[Any]](AbstractQuasiOperator[S]):
    split_method: AbstractSplitMethod

    def __init__(
        self,
        A: AbstractQuasiOperator[S],
        B: AbstractQuasiOperator[S],
        *,
        split_method: AbstractSplitMethod = Strang(),
        name: Optional[str] = None,
    ):

        if A.domain != B.domain:
            raise IncompatibleDomainError(
                f"Cannot add operators on different domains: "
                f"A={type(A).__name__} acts on {A.domain}, "
                f"but B={type(B).__name__} acts on {B.domain},"
            )

        self.children = (A, B)
        self.domain = A.domain
        self.split_method = split_method
        self.name = name

    def with_split_method(self, split_method: AbstractSplitMethod) -> Self:
        return cast(Self, _update_field(self, "split_method", split_method))

    def evaluate(self, t: RealScalarLike, y: S) -> Operator[S]:
        (A, B) = self.children
        return AddOperator(A(t, y), B(t, y), exponentiator=self.split_method)

    def quadrature(
        self, t_quad: ComplexArrayLike, weights: ComplexArrayLike, y_nodes: Iterable[S]
    ) -> Operator[S]:

        (A, B) = self.children

        return AddOperator(
            A.quadrature(t_quad, weights, y_nodes),
            B.quadrature(t_quad, weights, y_nodes),
            exponentiator=self.split_method,
        )

    def flow(self, h: ComplexScalarLike, y: S) -> S:
        return self.split_method.flow(self, h, y)

    @property
    def has_flow(self) -> bool:
        (A, B) = self.children
        return A.has_flow and B.has_flow

    @property
    def flow_order(self) -> Order:
        (A, B) = self.children
        return min_order(A.flow_order, B.flow_order, self.split_method.order)


class ScalarMulQuasiOperator[S: AbstractState[Any]](AbstractQuasiOperator[S]):
    u: AbstractControl

    def __init__(
        self, A: AbstractQuasiOperator[S], u: AbstractControl, *, name: Optional[str] = None
    ):

        self.children = (A,)
        self.u = u
        self.domain = A.domain
        self.name = name

    def evaluate(self, t: RealScalarLike, y: S) -> Operator[S]:
        (A,) = self.children
        return self.u(t) * A(t, y)

    def quadrature(
        self, t_quad: ComplexArrayLike, weights: ComplexArrayLike, y_nodes: Iterable[S]
    ) -> Operator[S]:

        (A,) = self.children
        return A.quadrature(t_quad, weights * jax.vmap(self.u)(t_quad), y_nodes)

    def flow(self, h: ComplexScalarLike, y: S) -> S:
        if not isinstance(self.u, ConstantControl):
            raise NotImplementedError

        (A,) = self.children
        return A.flow(self.u.u * h, y)

    @property
    def has_flow(self) -> bool:
        (A,) = self.children
        return A.has_flow and isinstance(self.u, ConstantControl)

    @property
    def flow_order(self) -> Order:
        (A,) = self.children
        return A.flow_order
