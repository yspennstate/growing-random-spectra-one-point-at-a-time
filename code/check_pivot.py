"""Exact random-pivot couplings. Run with Python 3.8+ (standard library).

Sets are frozensets of site indices. The returned joint table J[x,y]
gives the deletion kernel J[x,y]/Q[y] and growth kernel J[x,y]/P[x].
"""
from collections import defaultdict
from fractions import Fraction as F
from functools import lru_cache
from itertools import combinations, product
from math import prod


def check(condition, message):
    if not condition:
        raise AssertionError(message)


def normalize(weights):
    total = sum(weights.values())
    return {x: F(w, total) for x, w in weights.items() if w}


def law(field, size, minor_squared):
    return normalize({frozenset(x): minor_squared(x)*prod(field[i] for i in x)
                      for x in combinations(range(len(field)), size)})


def coupling(n, lower, upper):
    """Enumerate pivot choices and copied bits, keeping the original site labels."""
    check(len({len(x) for x in lower}) == 1, "lower size")
    sites = frozenset(range(n))

    def conditional(law, hits, misses):
        return normalize({x: w for x, w in law.items() if hits <= x and not x & misses})

    def probabilities(law, remaining):
        return {i: sum((w for x, w in law.items() if i in x), F(0))
                for i in remaining}

    # Check even those specifications the chosen pivots never visit.
    states = {}
    for bits in product((-1, 0, 1), repeat=n):
        hits = frozenset(i for i in sites if bits[i] == 1)
        misses = frozenset(i for i in sites if bits[i] == 0)
        P = conditional(lower, hits, misses)
        Q = conditional(upper, hits, misses)
        if not P or not Q:
            continue
        remaining = sites - hits - misses
        p, q = probabilities(P, remaining), probabilities(Q, remaining)
        check(all(p[i] <= q[i] for i in remaining), ("site order", hits, misses))
        states[hits, misses] = P, Q, p, q

    @lru_cache(None)
    def recurse(hits, misses):
        P, Q, p, q = states[hits, misses]
        active = [i for i in p if 0 < p[i] < 1]
        joint = defaultdict(F)
        if not active:
            x, = P
            for y in Q:
                joint[x, y] = Q[y]
        else:
            equal = [i for i in active if p[i] == q[i]]
            pivots = ({min(equal): F(1)} if equal else
                      normalize({i: p[i]*(1-p[i])/(q[i]-p[i]) for i in active}))
            for i, weight in pivots.items():
                for bit, mass in enumerate((1-q[i], q[i])):
                    if not mass:  # The upper law may force presence.
                        continue
                    child = (hits | {i}, misses) if bit else (hits, misses | {i})
                    for pair, value in recurse(*child).items():
                        joint[pair] += weight*mass*value
        rows, cols = defaultdict(F), defaultdict(F)
        for (x, y), value in joint.items():
            check(x <= y and value > 0, "support")
            rows[x] += value
            cols[y] += value
        check(rows == P and cols == Q, ("marginals", hits, misses))
        return dict(joint)

    joint = recurse(frozenset(), frozenset())
    return joint, len(states), recurse.cache_info().currsize


def four_sites(field):
    r = F(3, 5)
    rows = [(1, 0), (0, 1), (r, r), (r, -r)]

    def minor_squared(pair):
        (a, b), (c, d) = (rows[i] for i in pair)
        return (a*d-b*c)**2

    return law(field, 1, lambda x: 1), law(field, 2, minor_squared)


def projective(field, a, b):
    # Affine sites 0, 1, 2, 3, i, 2i. Squared determinants are unchanged
    # by conjugating the upper lifts, as in the six-site example.
    z = [(0, 0), (1, 0), (2, 0), (3, 0), (0, 1), (0, 2)]
    norm = [1+x*x+y*y for x, y in z]

    def chord(i, j):
        x, y = z[i]
        u, v = z[j]
        return F((x-u)**2 + (y-v)**2, norm[i]*norm[j])

    def squared(sites):
        return prod(chord(i, j) for i, j in combinations(sites, 2))

    return law(field, a+1, squared), law(field, b+1, squared)


def run(name, n, P, Q):
    joint, states, visited = coupling(n, P, Q)
    print(f"{name:25} {states:4} common states, {visited:4} visited, "
          f"{len(joint):3} positive pairs")


if __name__ == "__main__":
    for label, field in [("uniform", [1]*6), ("tilted", [2, 3, 5, 7, 11, 13])]:
        run(f"Four sites {label}", 4, *four_sites(field[:4]))
        for a, b in [(1, 2), (1, 3), (2, 3)]:
            run(f"CP1 degrees {a},{b} {label}", 6, *projective(field, a, b))
    # Regression for equality pivots: add a forced independent site.
    lower = law([1, 2], 1, lambda x: 1)
    run("Equality pivot", 3, lower, {x | {2}: w for x, w in lower.items()})
