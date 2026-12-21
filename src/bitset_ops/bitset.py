"""A dense, fixed-size bitset over universe {0, 1, ..., size-1},
backed by a single Python int. Python integers are arbitrary-precision,
so this is already "dense" in the sense that matters - every bit is
stored, none are skipped - without needing a hand-rolled array of
machine words.

The one thing that single-int representation demands constant care
about: Python's bitwise NOT (``~x``) produces an infinite two's-
complement negative number, not a size-bit flip. Every operation that
could produce a value with a 1 above bit ``size - 1`` masks it back
down immediately - this is the single most common bug in an int-backed
bitset, and it's why it has its own dedicated test.
"""

from __future__ import annotations

__all__ = ["BitSet", "BitSetError"]


class BitSetError(ValueError):
    pass


class BitSet:
    def __init__(self, size: int, bits: int = 0) -> None:
        if size <= 0:
            raise BitSetError("size must be positive")
        self.size = size
        self._mask = (1 << size) - 1
        self._bits = bits & self._mask

    @classmethod
    def from_indices(cls, size: int, indices: "list[int] | set[int]") -> "BitSet":
        result = cls(size)
        for index in indices:
            result.set(index)
        return result

    def _check_same_size(self, other: "BitSet") -> None:
        if self.size != other.size:
            raise BitSetError(
                f"bitsets of different sizes ({self.size} vs {other.size}) are not comparable"
            )

    def _check_index(self, index: int) -> None:
        if not (0 <= index < self.size):
            raise BitSetError(f"index {index} out of range for size {self.size}")

    def set(self, index: int) -> None:
        self._check_index(index)
        self._bits |= 1 << index

    def clear(self, index: int) -> None:
        self._check_index(index)
        self._bits &= ~(1 << index)

    def toggle(self, index: int) -> None:
        self._check_index(index)
        self._bits ^= 1 << index

    def test(self, index: int) -> bool:
        self._check_index(index)
        return bool(self._bits & (1 << index))

    def count(self) -> int:
        return self._bits.bit_count()

    def is_empty(self) -> bool:
        return self._bits == 0

    def indices(self) -> list[int]:
        """Every set bit's index, ascending - extracted one at a time
        via the ``x & -x`` lowest-set-bit trick rather than testing
        every index from 0 to size-1, so an almost-empty bitset over a
        huge universe is still cheap to iterate."""
        result = []
        remaining = self._bits
        while remaining:
            lowest = remaining & -remaining
            result.append(lowest.bit_length() - 1)
            remaining ^= lowest
        return result

    def union(self, other: "BitSet") -> "BitSet":
        self._check_same_size(other)
        return BitSet(self.size, self._bits | other._bits)

    def intersection(self, other: "BitSet") -> "BitSet":
        self._check_same_size(other)
        return BitSet(self.size, self._bits & other._bits)

    def difference(self, other: "BitSet") -> "BitSet":
        self._check_same_size(other)
        return BitSet(self.size, self._bits & ~other._bits)

    def symmetric_difference(self, other: "BitSet") -> "BitSet":
        self._check_same_size(other)
        return BitSet(self.size, self._bits ^ other._bits)

    def complement(self) -> "BitSet":
        # ~self._bits is an infinite-precision negative number in
        # Python; masking to self._mask is what actually makes this a
        # size-bit flip rather than nonsense.
        return BitSet(self.size, (~self._bits) & self._mask)

    def shift_left(self, amount: int) -> "BitSet":
        """Bits shifted past index size-1 fall off the end and are
        discarded, not wrapped or extended - masking after the shift
        is what enforces that, the same concern as complement()."""
        if amount < 0:
            raise BitSetError("shift amount must be non-negative")
        return BitSet(self.size, (self._bits << amount) & self._mask)

    def shift_right(self, amount: int) -> "BitSet":
        if amount < 0:
            raise BitSetError("shift amount must be non-negative")
        return BitSet(self.size, self._bits >> amount)

    def is_subset_of(self, other: "BitSet") -> bool:
        self._check_same_size(other)
        return (self._bits & ~other._bits) == 0

    def is_superset_of(self, other: "BitSet") -> bool:
        return other.is_subset_of(self)

    def is_disjoint_from(self, other: "BitSet") -> bool:
        self._check_same_size(other)
        return (self._bits & other._bits) == 0

    def copy(self) -> "BitSet":
        return BitSet(self.size, self._bits)

    def __eq__(self, other: object) -> bool:
        return isinstance(other, BitSet) and self.size == other.size and self._bits == other._bits

    def __hash__(self) -> int:
        return hash((self.size, self._bits))

    def __len__(self) -> int:
        return self.count()

    def __contains__(self, index: int) -> bool:
        return 0 <= index < self.size and self.test(index)

    def __iter__(self):
        return iter(self.indices())

    def __str__(self) -> str:
        return "{" + ", ".join(str(i) for i in self.indices()) + "}"

    def __repr__(self) -> str:
        return f"BitSet(size={self.size}, indices={self.indices()})"
