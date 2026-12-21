import pytest

from bitset_ops.bitset import BitSet, BitSetError


class TestConstruction:
    def test_empty_bitset(self):
        bs = BitSet(8)
        assert bs.is_empty()

    def test_from_indices(self):
        bs = BitSet.from_indices(8, [1, 3, 5])
        assert bs.indices() == [1, 3, 5]

    def test_zero_or_negative_size_refused(self):
        with pytest.raises(BitSetError):
            BitSet(0)
        with pytest.raises(BitSetError):
            BitSet(-1)

    def test_constructing_with_raw_bits_above_size_masks_them_off(self):
        """Passing a raw int with bits set beyond the declared size
        must silently discard those extra high bits, not raise and
        not leak them into later operations."""
        bs = BitSet(4, bits=0b11110101)  # bits 0,2 are in range; bits 4-7 are not
        assert bs.indices() == [0, 2]


class TestSetClearToggleTest:
    def test_set_and_test(self):
        bs = BitSet(8)
        bs.set(3)
        assert bs.test(3) is True
        assert bs.test(2) is False

    def test_clear(self):
        bs = BitSet(8)
        bs.set(3)
        bs.clear(3)
        assert bs.test(3) is False

    def test_toggle(self):
        bs = BitSet(8)
        bs.toggle(3)
        assert bs.test(3) is True
        bs.toggle(3)
        assert bs.test(3) is False

    def test_out_of_range_index_refused(self):
        bs = BitSet(8)
        with pytest.raises(BitSetError):
            bs.set(8)
        with pytest.raises(BitSetError):
            bs.set(-1)

    def test_contains(self):
        bs = BitSet(8)
        bs.set(2)
        assert 2 in bs
        assert 3 not in bs
        assert 100 not in bs  # out of range, not an error via __contains__


class TestCountAndIteration:
    def test_count(self):
        bs = BitSet.from_indices(16, [1, 3, 5, 7])
        assert bs.count() == 4
        assert len(bs) == 4

    def test_indices_ascending(self):
        bs = BitSet.from_indices(32, [31, 0, 15, 7])
        assert bs.indices() == [0, 7, 15, 31]

    def test_iteration_matches_indices(self):
        bs = BitSet.from_indices(16, [2, 4, 6])
        assert list(bs) == bs.indices()

    def test_empty_bitset_has_no_indices(self):
        assert BitSet(16).indices() == []


class TestSetAlgebra:
    def test_union(self):
        a = BitSet.from_indices(16, [1, 3, 5])
        b = BitSet.from_indices(16, [3, 4, 5])
        assert a.union(b).indices() == [1, 3, 4, 5]

    def test_intersection(self):
        a = BitSet.from_indices(16, [1, 3, 5])
        b = BitSet.from_indices(16, [3, 4, 5])
        assert a.intersection(b).indices() == [3, 5]

    def test_difference(self):
        a = BitSet.from_indices(16, [1, 3, 5])
        b = BitSet.from_indices(16, [3, 4, 5])
        assert a.difference(b).indices() == [1]

    def test_symmetric_difference(self):
        a = BitSet.from_indices(16, [1, 3, 5])
        b = BitSet.from_indices(16, [3, 4, 5])
        assert a.symmetric_difference(b).indices() == [1, 4]

    def test_operations_do_not_mutate_operands(self):
        a = BitSet.from_indices(16, [1, 3, 5])
        b = BitSet.from_indices(16, [3, 4, 5])
        a.union(b)
        a.intersection(b)
        assert a.indices() == [1, 3, 5]
        assert b.indices() == [3, 4, 5]

    def test_mismatched_sizes_refused(self):
        a = BitSet(8)
        b = BitSet(16)
        with pytest.raises(BitSetError):
            a.union(b)
        with pytest.raises(BitSetError):
            a.intersection(b)
        with pytest.raises(BitSetError):
            a.difference(b)


class TestComplement:
    def test_complement_of_empty_is_full(self):
        bs = BitSet(4)
        assert bs.complement().indices() == [0, 1, 2, 3]

    def test_complement_of_full_is_empty(self):
        bs = BitSet.from_indices(4, [0, 1, 2, 3])
        assert bs.complement().is_empty()

    def test_double_complement_is_identity(self):
        bs = BitSet.from_indices(8, [1, 3, 5])
        assert bs.complement().complement() == bs

    def test_complement_never_sets_a_bit_outside_the_universe(self):
        """The single most common int-backed-bitset bug: Python's ~x
        is an infinite two's-complement negative, and forgetting to
        mask it back to `size` bits would make complement() silently
        carry an infinite tail of set bits above size-1."""
        bs = BitSet(8, bits=0b00000001)
        comp = bs.complement()
        assert comp._bits <= comp._mask
        assert comp._bits.bit_length() <= 8


class TestShifts:
    def test_shift_left_moves_bits_up(self):
        bs = BitSet.from_indices(16, [1, 2])
        assert bs.shift_left(2).indices() == [3, 4]

    def test_shift_right_moves_bits_down(self):
        bs = BitSet.from_indices(16, [3, 4])
        assert bs.shift_right(2).indices() == [1, 2]

    def test_shift_left_drops_bits_that_fall_off_the_top(self):
        """A bit shifted past index size-1 is discarded, not wrapped
        around or silently extended past the universe's size."""
        bs = BitSet.from_indices(8, [6, 7])
        shifted = bs.shift_left(2)
        assert shifted.is_empty()

    def test_shift_right_drops_bits_that_fall_off_the_bottom(self):
        bs = BitSet.from_indices(8, [0, 1])
        shifted = bs.shift_right(2)
        assert shifted.is_empty()

    def test_negative_shift_amount_refused(self):
        bs = BitSet(8)
        with pytest.raises(BitSetError):
            bs.shift_left(-1)
        with pytest.raises(BitSetError):
            bs.shift_right(-1)


class TestSubsetSupersetDisjoint:
    def test_subset(self):
        a = BitSet.from_indices(16, [1, 3])
        b = BitSet.from_indices(16, [1, 3, 5])
        assert a.is_subset_of(b) is True
        assert b.is_subset_of(a) is False

    def test_superset(self):
        a = BitSet.from_indices(16, [1, 3])
        b = BitSet.from_indices(16, [1, 3, 5])
        assert b.is_superset_of(a) is True

    def test_equal_sets_are_subsets_of_each_other(self):
        a = BitSet.from_indices(16, [1, 3])
        b = BitSet.from_indices(16, [1, 3])
        assert a.is_subset_of(b) and b.is_subset_of(a)

    def test_disjoint(self):
        a = BitSet.from_indices(16, [1, 3])
        b = BitSet.from_indices(16, [5, 7])
        assert a.is_disjoint_from(b) is True

    def test_not_disjoint(self):
        a = BitSet.from_indices(16, [1, 3])
        b = BitSet.from_indices(16, [3, 7])
        assert a.is_disjoint_from(b) is False


class TestEquality:
    def test_equal_bitsets(self):
        a = BitSet.from_indices(16, [1, 3])
        b = BitSet.from_indices(16, [1, 3])
        assert a == b

    def test_different_sizes_are_never_equal(self):
        a = BitSet.from_indices(8, [1, 3])
        b = BitSet.from_indices(16, [1, 3])
        assert a != b

    def test_copy_is_independent(self):
        a = BitSet.from_indices(16, [1, 3])
        b = a.copy()
        b.set(5)
        assert 5 not in a
        assert a == BitSet.from_indices(16, [1, 3])
