# type: ignore
from dataclasses import dataclass, field
from enum import IntEnum

__all__ = ["Order", "EXACT", "TOLERANCE", "UNDEFINED"]


class OrderType(IntEnum):
    UNDEFINED = -1
    TOLERANCE = 0
    NUMERIC = 1
    EXACT = 2


@dataclass(frozen=True)
class Order:
    p: int = field(default=0)
    order_type: OrderType = field(default=OrderType.NUMERIC, kw_only=True)

    def __eq__(self, other: Order | int) -> bool:
        if isinstance(other, int):
            return self.order_type == OrderType.NUMERIC and self.p == other

        if self.order_type == OrderType.NUMERIC and other.order_type == OrderType.NUMERIC:
            return self.p == other.p

        return self.order_type == other.order_type

    def __lt__(self, other: Order | int) -> bool:
        if isinstance(other, int):
            if self.order_type == OrderType.UNDEFINED:
                return False
            if self.order_type == OrderType.EXACT:
                return True
            return self.p < other

        if self.order_type == OrderType.NUMERIC and other.order_type == OrderType.NUMERIC:
            return self.p < other.p

        return self.order_type < other.order_type

    def __le__(self, other: Order | int) -> bool:
        return (self < other) | (self == other)

    def __gt__(self, other: Order | int) -> bool:
        return not (self <= other)

    def __ge__(self, other: Order | int) -> bool:
        return not (self < other)


EXACT = Order(order_type=OrderType.EXACT)
TOLERANCE = Order(order_type=OrderType.TOLERANCE)
UNDEFINED = Order(order_type=OrderType.UNDEFINED)
