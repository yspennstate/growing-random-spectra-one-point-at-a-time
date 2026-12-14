"""Exact finite CP^1 checks for the randomized pivot lemma. Run with Python 3.8+ (stdlib only).

K[Y, X] is the conditional probability of retaining X given Y. Enumerate
all pivot choices, merging reveal histories with the same present/absent
sites. This tests finite laws only, without estimating a continuum bound.
"""
from collections import defaultdict
from fractions import Fraction
from functools import lru_cache
from itertools import combinations
from math import prod


def distance_squared(x, y):
    """D(x,y) for homogeneous coordinates [a : b + ic], including infinity."""
    a, b, c = x
    d, e, f = y
    return Fraction((a*e - b*d)**2 + (a*f - c*d)**2,
                    (a*a + b*b + c*c) * (d*d + e*e + f*f))


def normalize(weights):
    total = sum(weights.values())
    assert total > 0
    return {key: Fraction(w, total) for key, w in weights.items()}


def spherical_law(points, weights, size):
    assert len(points) == len(weights) and min(weights) > 0
    pairs = {(i, j): distance_squared(points[i], points[j])
             for i, j in combinations(range(len(points)), 2)}
    assert all(0 < d <= 1 for d in pairs.values())
    return normalize({
        frozenset(A): prod(weights[i] for i in A) *
                      prod(pairs[ij] for ij in combinations(A, 2))
        for A in combinations(range(len(points)), size)
    })


def pivot_kernel(sites, P, Q):
    """Specialize the randomized reveal to consecutive full-support laws."""
    def condition(law, hits, misses):
        return normalize({A: w for A, w in law.items()
                          if hits <= A and misses.isdisjoint(A)})

    @lru_cache(maxsize=None)
    def visit(hits, misses):
        lower = condition(P, hits, misses)
        upper = condition(Q, hits, misses)
        if len(lower) == 1:
            assert hits in lower
            return {(Y, hits): Fraction(1) for Y in upper}

        scores = {}
        for i in sorted(sites - hits - misses):
            p = sum(w for X, w in lower.items() if i in X)
            q = sum(w for Y, w in upper.items() if i in Y)
            assert 0 < p < q <= 1
            scores[i] = p * (1 - p) / (q - p)

        K = defaultdict(Fraction)
        for i, prob in normalize(scores).items():
            # Given Y the revealed bit is fixed. Each Y appears in exactly
            # one child kernel for this pivot, even when q_i = 1.
            for present in (True, False):
                if not any((i in Y) == present for Y in upper):
                    continue
                branch = (hits | {i}, misses) if present else (hits, misses | {i})
                for edge, value in visit(*branch).items():
                    K[edge] += prob * value
        return dict(K)

    result = visit(frozenset(), frozenset())
    visit.cache_clear()
    return result


def check(points, weights, n):
    sites = frozenset(range(len(points)))
    P = spherical_law(points, weights, n)
    Q = spherical_law(points, weights, n + 1)
    K = pivot_kernel(sites, P, Q)
    assert set(K) == {(Y, Y - {i}) for Y in Q for i in Y}
    assert min(K.values()) > 0
    lower, upper = defaultdict(Fraction), defaultdict(Fraction)
    for (Y, X), prob in K.items():
        joint = Q[Y] * prob
        lower[X] += joint
        upper[Y] += joint
    assert lower == P and upper == Q
    assert sum(lower.values()) == sum(upper.values()) == 1
    return len(K)


if __name__ == "__main__":
    if not __debug__:
        raise SystemExit("Run without -O so that the exact checks are enabled.")
    octahedron = [(1, 0, 0), (0, 1, 0), (1, 1, 0), (1, -1, 0),
                  (1, 0, 1), (1, 0, -1)]
    irregular = octahedron[:5] + [(2, 1, -1), (3, -2, 1)]
    for points, weights in [(octahedron, [1]*6), (irregular, [2, 3, 5, 7, 11, 13, 17])]:
        N = len(points)
        count = sum(check(points, weights, n) for n in range(1, N))
        print(f"{N} sites, {N-1} size pairs, {count} positive deletions, "
              "both marginals exact.")
