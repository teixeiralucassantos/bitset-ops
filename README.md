# bitset-ops

A dense, fixed-size bitset with the full complement of set algebra -
union, intersection, difference, symmetric difference, complement,
subset/superset/disjoint tests, and masking-aware shifts - built on a
single Python int.

## Decisions worth knowing

- **Backed by one arbitrary-precision Python int, not a hand-rolled
  array of machine words.** Python ints already store every bit (none
  are skipped or compressed), so this is "dense" in exactly the sense
  that matters, without the extra bug surface of manually splitting a
  universe across word boundaries.
- **Every operation that could set a bit above `size - 1` masks the
  result immediately.** Python's `~x` produces an infinite two's-
  complement negative number, not a size-bit flip - forgetting to mask
  `complement()`'s result is the single most common bug in an
  int-backed bitset, and it has its own dedicated regression test
  checking the result's bit length directly, not just its displayed
  indices.
- **Shifting drops bits that cross the universe's edge**, rather than
  wrapping them around to the other side or silently growing the
  bitset past its declared size. `shift_left` and `shift_right` are
  genuinely different operations from a circular/rotating shift, and
  the tests check the dropped bit is gone, not merely that the
  remaining bits look plausible.
- **Two bitsets of different declared sizes are never compared or
  combined** - `union`, `intersection`, `is_subset_of`, and friends all
  raise rather than silently treating a smaller bitset as
  zero-padded. A "feature flags for 64 users" bitset and one for "32
  users" combined without a size check would silently produce a result
  whose meaning depends on which internal representation detail you
  didn't notice.

## Usage

```python
from bitset_ops import BitSet

cohort_a = BitSet.from_indices(64, [2, 5, 10, 17])
cohort_b = BitSet.from_indices(64, [5, 10, 20])

cohort_a.intersection(cohort_b)   # {5, 10}
cohort_a.union(cohort_b).complement()  # every flag enabled for neither cohort
```

## Tests

`pytest` (36 tests) plus an end-to-end demo modeling feature-flag
cohorts with set algebra, a shifting "rolling event window," and a
double-complement identity check.

- `test_complement_never_sets_a_bit_outside_the_universe` and
  `test_shift_left_drops_bits_that_fall_off_the_top` are the direct
  regression coverage for the masking decisions above.
- `test_constructing_with_raw_bits_above_size_masks_them_off`'s first
  draft had the expected indices wrong (a binary-arithmetic slip on my
  part working out which bits of `0b11110101` survive a 4-bit mask) -
  fixed by recomputing the expectation bit by bit, not the library.
- The demo's own first run had a similarly wrong assumption: it
  expected index 15 to disappear after a left-shift, not noticing that
  index 14's bit correctly moves *into* 15 in the same shift - only
  the bit that was already at 15, now at 16, is the one actually
  dropped. Fixed the demo's check, not the library.

## Known limitations

- Fixed universe size, set at construction - no resizing.
- No bitwise rotation (circular shift); `shift_left`/`shift_right`
  genuinely discard bits that cross an edge rather than wrapping them.
- Indexing and iteration are O(k) in the number of set bits for
  `indices()`, but any single bit test/set/clear is O(1) regardless of
  how large `size` is, since the underlying int operations are native.
