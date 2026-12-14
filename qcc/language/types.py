"""The two types of the language: unsigned integers of a fixed width, and Booleans."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Union

MIN_WIDTH = 1
MAX_WIDTH = 4


@dataclass(frozen=True)
class Bool:
    def __str__(self) -> str:
        return "Bool"


@dataclass(frozen=True)
class UInt:
    width: int

    @property
    def modulus(self) -> int:
        return 1 << self.width

    @property
    def max_value(self) -> int:
        return self.modulus - 1

    def __str__(self) -> str:
        return f"UInt({self.width})"


Type = Union[Bool, UInt]
