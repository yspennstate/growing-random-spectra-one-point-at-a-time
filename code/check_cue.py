"""Exact finite checks for the CUE window obstruction. Run with Python 3.

All expectations below concern the symmetric majorant of B. The distribution
of the ordering is unknown, so we do not evaluate E[B] itself.
"""
from itertools import permutations
from fractions import Fraction
from math import comb, prod

M, L = 77, 4962
HORIZON = M + 2 * L - 1


def check_windows():
    assert HORIZON == 10000
    for a in range(1, HORIZON):
        # Second difference of the CUE trace variance at lag a.
        assert min(a, a + 1) - 2 * min(a, a) + min(a, a - 1) == -1

    # Number of pairs (s,t) in [0,L)^2 with s - t = r, by intersection.
    weights = {}
    for k in range(M + 1, HORIZON + 1):
        r = k - M - L
        pairs = min(L, L + r) - max(0, r)
        assert pairs == L - abs(r) > 0
        weights[r] = Fraction(pairs, L * L)
    assert sum(weights.values()) == 1 and weights[0] == Fraction(1, L)
    assert all(weights[r] == weights[-r] for r in weights)
    return weights


def check_edges():
    """Embed every summand of B in the two ordered symmetric sums."""
    forward, backward, triples = set(), set(), set()
    for d in range(1, M):
        for j, ell in permutations(range(1, M - d + 1), 2):
            a, b, c, e = q = (j, j + d, ell, ell + d)
            assert (len(set(q)) == 3) == (abs(j - ell) == d)
            if abs(j - ell) == d:
                # Start the triple at the endpoint of the first edge.
                # For a == e the original argument is the reciprocal.
                if b == c:
                    triple = (a, b, e)
                else:
                    assert a == e
                    triple = (b, a, c)
                x, y, z = triple
                assert len(set(triple)) == 3 and x + z == 2 * y
                assert triple not in triples
                triples.add(triple)
            else:
                assert len(set(q)) == 4
                rev = (b, a, e, c)
                # The positive and negative indices exchange places.
                assert {rev[0], rev[3]} == {b, c}
                assert {rev[1], rev[2]} == {a, e}
                assert q not in forward and rev not in backward
                forward.add(q)
                backward.add(rev)
    assert forward.isdisjoint(backward) and len(forward) == len(backward)
    assert len(forward) + len(triples) == sum(n * (n - 1) for n in range(1, M))
    assert len(triples) == 2 * sum(max(M - 2 * d, 0) for d in range(1, M))
    assert all((z, y, x) in triples for x, y, z in triples)
    print(f"Directed pairs: {len(forward)} disjoint, {len(triples)} overlapping")


def cycles(p):
    unused = set(range(len(p)))
    while unused:
        i = min(unused)
        cycle = []
        while i in unused:
            unused.remove(i)
            cycle.append(i)
            i = p[i]
        assert i == cycle[0]
        yield tuple(cycle)


def kernel_count(parts, powers):
    """Count index assignments in one term of the kernel determinant.

    Orthogonality requires t_i = t_{p^{-1}(i)} - powers[i]. Each cycle
    permits an independent translate of its partial sums into [0,M).
    """
    count = 1
    for cycle in parts:
        offset = lo = hi = 0
        for i in cycle:
            offset -= powers[i]
            lo, hi = min(lo, offset), max(hi, offset)
        if offset:
            return 0
        count *= max(M - (hi - lo), 0)
    return count


def symmetric_expectation(pattern, weights):
    n = len(pattern)
    terms = []
    for p in permutations(range(n)):
        parts = tuple(cycles(p))
        inversions = sum(x > y for i, x in enumerate(p) for y in p[i + 1:])
        sign = (-1) ** inversions
        assert sign == (-1) ** (n - len(parts))
        terms.append((p, parts, sign))

    total = Fraction(0)
    for r, weight in weights.items():
        powers = tuple(r * x for x in pattern)
        coefficient = matches = 0
        for p, parts, sign in terms:
            count = kernel_count(parts, powers)
            coefficient += sign * count
            if r and any(len(c) == 1 for c in parts):
                assert count == 0
            elif r and n == 4:
                if len(parts) == 1:
                    assert sign == -1
                else:
                    assert sign == 1 and all(len(c) == 2 for c in parts)
                    if all(powers[i] == -powers[p[i]] for i in range(n)):
                        matches += 1
                        assert count == max(M - abs(r), 0) ** 2
                    else:
                        assert count == 0
        if r == 0:
            assert coefficient == prod(range(M - n + 1, M + 1))
        elif n == 4:
            assert matches == 2
            assert coefficient <= 2 * max(M - abs(r), 0) ** 2
        total += weight * coefficient
    return total


def main():
    weights = check_windows()
    check_edges()
    triple = symmetric_expectation((1, -2, 1), weights)
    quad = symmetric_expectation((1, -1, -1, 1), weights)
    falling = M * (M - 1) * (M - 2) * (M - 3)
    squares = sum((M - r) ** 2 for r in range(1, M))
    assert 0 <= triple <= Fraction(M**3, L)
    assert 0 <= quad <= Fraction(falling + 4 * squares, L)
    bound = Fraction(falling // 2 + 2 * squares + M**3, L)
    assert quad / 2 + triple <= bound < 3425
    print(f"Symmetric majorant expectation = {quad / 2 + triple}")
    print(f"E[B] <= {bound} < 3425")

    assert sum(M - d for d in range(1, M)) == comb(M, 2) == 2926
    # Square only after verifying that both sides are nonnegative.
    assert 0 < 4 * (M - 1) * (comb(M, 2) + 3425) < (1467 - M) ** 2
    assert M < 1467 < Fraction(M**2, 4) == Fraction("1482.25")
    print("Contradiction verified: RHS < 1467 < 1482.25 = LHS")


if __name__ == "__main__":
    if not __debug__:
        raise SystemExit("Run without -O to enable the checks.")
    main()
