from __future__ import annotations

from collections import deque
from typing import Generic, Iterable, TypeVar


T = TypeVar("T")


class ReplayBuffer(Generic[T]):
    def __init__(self, capacity: int = 128) -> None:
        self._items: deque[T] = deque(maxlen=capacity)

    def append(self, item: T) -> None:
        self._items.append(item)

    def extend(self, items: Iterable[T]) -> None:
        self._items.extend(items)

    def __len__(self) -> int:
        return len(self._items)

    def items(self) -> list[T]:
        return list(self._items)

