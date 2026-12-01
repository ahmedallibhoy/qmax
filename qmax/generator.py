from abc import abstractmethod
from typing import Any, Iterable, Mapping, Optional, Self, cast

import equinox as eqx
import jax
import jax.numpy as jnp

from ._internal import _update_field
from ._types import ComplexArrayLike, ComplexScalarLike, RealArrayLike, RealScalarLike
from .control import AbstractControl, ControlInput
from .exponentiators.base import Order, min_order
from .exponentiators.split import AbstractSplitMethod, Strang
from .expression_tree import ExpressionTree
from .hilbert_space import AbstractState
from .operator import AddOperator, IncompatibleDomainError, Operator

__all__ = ["AbstractGenerator", "ConstantGenerator"]

type OperatorLike[S: AbstractState[Any]] = Operator[S] | AbstractGenerator[S]

type Coefficient = ComplexScalarLike | AbstractControl


class AbstractGenerator[S: AbstractState[Any]](ExpressionTree["AbstractGenerator", S]):
    all_inputs: frozenset[ControlInput] = eqx.field(
        default=frozenset(), converter=frozenset, kw_only=True, static=True
    )

    @abstractmethod
    def quadrature(
        self,
        t_quad: ComplexArrayLike,
        weights: ComplexArrayLike,
        y_nodes: Optional[Iterable[S]],
        u_nodes: Mapping[ControlInput, RealArrayLike],
    ) -> Operator[S]:
        pass

    def __call__(
        self, t: RealScalarLike, y: S, u: Mapping[ControlInput, RealScalarLike]
    ) -> Operator[S]:
        u_nodes = jax.tree_util.tree_map(lambda u_val: jnp.atleast_1d(u_val), u)

        return self.quadrature(jnp.atleast_1d(t), jnp.ones(1), [y], u_nodes)

    def bind_inputs(self, inputs: Mapping[ControlInput, AbstractControl]) -> AbstractGenerator[S]:
        return self

    @property
    def is_controlled(self) -> bool:
        return bool(self.all_inputs)

    @property
    def is_linear(self) -> bool:
        return False

    @property
    def is_timeinvariant(self) -> bool:
        return False

    @property
    def has_flow(self) -> bool:
        return False

    def flow(self, dt: ComplexScalarLike, y: S) -> S:
        raise NotImplementedError

    @property
    def flow_order(self) -> Order:
        return None

    def __add__(self, other: OperatorLike[S]) -> AbstractGenerator[S]:
        if jnp.isscalar(other):
            other = cast(ComplexScalarLike, other) * self.domain.identity()

        if isinstance(other, Operator):
            other = ConstantGenerator(other)

        if not isinstance(other, AbstractGenerator):
            return NotImplemented

        return AddGenerator(self, other)

    def __radd__(self, other: OperatorLike[S]) -> AbstractGenerator[S]:
        if jnp.isscalar(other):
            other = cast(ComplexScalarLike, other) * self.domain.identity()

        if isinstance(other, Operator):
            other = ConstantGenerator(other)

        if not isinstance(other, AbstractGenerator):
            return NotImplemented

        return AddGenerator(other, self)

    def __sub__(self, other: OperatorLike[S]) -> AbstractGenerator[S]:
        return self + (-other)

    def __rsub__(self, other: OperatorLike[S]) -> AbstractGenerator[S]:
        return (-self) + other

    def __mul__(self, other: Coefficient) -> AbstractGenerator[S]:
        if isinstance(other, ControlInput):
            return ControlledGenerator(self, other)

        if not (jnp.isscalar(other) or isinstance(other, AbstractControl)):
            return NotImplemented

        return ScalarMulGenerator(self, other)

    def __rmul__(self, other: Coefficient) -> AbstractGenerator[S]:
        if isinstance(other, ControlInput):
            return ControlledGenerator(self, other)

        if not (jnp.isscalar(other) or isinstance(other, AbstractControl)):
            return NotImplemented

        return ScalarMulGenerator(self, other)

    def __truediv__(self, other: Coefficient) -> AbstractGenerator[S]:
        if not jnp.isscalar(other):
            return NotImplemented

        return ScalarMulGenerator(self, 1.0 / cast(ComplexScalarLike, other))

    def __neg__(self) -> AbstractGenerator[S]:
        return -1.0 * self


class ConstantGenerator[S: AbstractState[Any]](AbstractGenerator[S]):
    op: Operator

    def __init__(self, op: Operator[S]):
        self.op = op
        self.domain = op.domain
        self.all_inputs = frozenset()

    def quadrature(
        self,
        t_quad: ComplexArrayLike,
        weights: ComplexArrayLike,
        y_nodes: Optional[Iterable[S]],
        u_nodes: Mapping[ControlInput, RealArrayLike],
    ) -> Operator[S]:
        return jnp.sum(weights) * self.op

    @property
    def is_linear(self) -> bool:
        return True

    @property
    def is_timeinvariant(self) -> bool:
        return True

    @property
    def has_flow(self) -> bool:
        return True

    def flow(self, dt: ComplexScalarLike, y: S) -> S:
        return self.op.exp(-1j * dt / self.domain.hbar, y)

    @property
    def flow_order(self) -> Order:
        return self.op.tree_order

    @property
    def default_name(self) -> str:
        return f"{self.op}"


class ControlledGenerator[S: AbstractState[Any]](AbstractGenerator[S]):
    control_input: ControlInput = eqx.field(kw_only=True, static=True)

    def __init__(
        self, A: AbstractGenerator[S], control_input: ControlInput, *, name: Optional[str] = None
    ):
        self.children = (A,)
        self.control_input = control_input
        self.domain = A.domain
        self.name = name
        self.all_inputs = A.all_inputs | {control_input}  # pyright: ignore[reportUnhashable]

    def quadrature(
        self,
        t_quad: ComplexArrayLike,
        weights: ComplexArrayLike,
        y_nodes: Optional[Iterable[S]],
        u_nodes: Mapping[ControlInput, RealArrayLike],
    ) -> Operator[S]:

        (A,) = self.children
        return A.quadrature(t_quad, u_nodes[self.control_input] * weights, y_nodes, u_nodes)

    def bind_inputs(self, inputs: Mapping[ControlInput, AbstractControl]) -> AbstractGenerator[S]:
        (A,) = self.children
        A = A.bind_inputs(inputs)
        if self.control_input not in inputs:
            return ControlledGenerator(A, self.control_input, name=self.name)

        u = inputs[self.control_input]
        if isinstance(u, ControlInput):
            return ControlledGenerator(A, u, name=self.name)
        return ScalarMulGenerator(A, u, name=self.name)

    @property
    def is_linear(self) -> bool:
        (A,) = self.children
        return A.is_linear

    @property
    def is_timeinvariant(self) -> bool:
        (A,) = self.children
        return A.is_timeinvariant

    @property
    def default_name(self) -> str:
        (A,) = self.children
        return f"{self.control_input} * {A}"


class AddGenerator[S: AbstractState[Any]](AbstractGenerator[S]):
    split_method: AbstractSplitMethod

    def __init__(
        self,
        A: AbstractGenerator[S],
        B: AbstractGenerator[S],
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
        self.all_inputs = A.all_inputs | B.all_inputs

    def with_split_method(self, split_method: AbstractSplitMethod) -> Self:
        return cast(Self, _update_field(self, "split_method", split_method))

    def quadrature(
        self,
        t_quad: ComplexArrayLike,
        weights: ComplexArrayLike,
        y_nodes: Optional[Iterable[S]],
        u_nodes: Mapping[ControlInput, RealArrayLike],
    ) -> Operator[S]:

        (A, B) = self.children

        return AddOperator(
            A.quadrature(t_quad, weights, y_nodes, u_nodes),
            B.quadrature(t_quad, weights, y_nodes, u_nodes),
            exponentiator=self.split_method,
        )

    def bind_inputs(self, inputs: Mapping[ControlInput, AbstractControl]) -> AbstractGenerator[S]:
        (A, B) = self.children
        return AddGenerator(
            A.bind_inputs(inputs),
            B.bind_inputs(inputs),
            split_method=self.split_method,
            name=self.name,
        )

    @property
    def is_linear(self) -> bool:
        (A, B) = self.children
        return A.is_linear and B.is_linear

    @property
    def is_timeinvariant(self) -> bool:
        (A, B) = self.children
        return A.is_timeinvariant and B.is_timeinvariant

    @property
    def has_flow(self) -> bool:
        (A, B) = self.children
        return A.has_flow and B.has_flow

    def flow(self, dt: ComplexScalarLike, y: S) -> S:
        return self.split_method.flow(self, dt, y)

    @property
    def flow_order(self) -> Order:
        (A, B) = self.children
        return min_order(A.flow_order, B.flow_order, self.split_method.order)

    @property
    def default_name(self) -> str:
        (A, B) = self.children
        return f"({A} + {B})"


class ScalarMulGenerator[S: AbstractState[Any]](AbstractGenerator[S]):
    coeff: Coefficient

    def __init__(self, A: AbstractGenerator[S], coeff: Coefficient, *, name: Optional[str] = None):

        self.children = (A,)
        self.coeff = coeff
        self.domain = A.domain
        self.name = name
        self.all_inputs = A.all_inputs

    def quadrature(
        self,
        t_quad: ComplexArrayLike,
        weights: ComplexArrayLike,
        y_nodes: Optional[Iterable[S]],
        u_nodes: Mapping[ControlInput, RealArrayLike],
    ) -> Operator[S]:

        if not isinstance(self.coeff, AbstractControl):
            coeff_quad = self.coeff
        else:
            coeff_quad = jax.vmap(self.coeff)(t_quad)

        (A,) = self.children
        return A.quadrature(t_quad, weights * coeff_quad, y_nodes, u_nodes)

    def bind_inputs(self, inputs: Mapping[ControlInput, AbstractControl]) -> AbstractGenerator[S]:
        (A,) = self.children
        return ScalarMulGenerator(A.bind_inputs(inputs), self.coeff, name=self.name)

    @property
    def is_linear(self) -> bool:
        (A,) = self.children
        return A.is_linear

    @property
    def is_timeinvariant(self) -> bool:
        (A,) = self.children
        return A.is_timeinvariant and not isinstance(self.coeff, AbstractControl)

    @property
    def has_flow(self) -> bool:
        (A,) = self.children
        return A.has_flow and not isinstance(self.coeff, AbstractControl)

    def flow(self, dt: ComplexScalarLike, y: S) -> S:
        if not self.has_flow:
            raise NotImplementedError

        (A,) = self.children
        return A.flow(cast(ComplexScalarLike, self.coeff) * dt, y)

    @property
    def flow_order(self) -> Order:
        (A,) = self.children
        return A.flow_order

    @property
    def default_name(self) -> str:
        (A,) = self.children
        return f"{self.coeff} * {A}"
