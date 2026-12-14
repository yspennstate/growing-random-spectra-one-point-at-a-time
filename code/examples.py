"""Small conditional samplers in floating point. Angles are always in radians.
Inputs to the rules must have the distributions in the paper for the output
marginal statements to apply. This module uses Python's standard library only.
"""
import itertools
import math
import random
from check_matching import score, DEN

COEFFICIENTS = score()
MATCHINGS = (((0, 1), (2, 3)), ((0, 2), (1, 3)), ((0, 3), (1, 2)))


def insert_gue(x, rng):
    """Retain the one-point standard normal input, add one GUE eigenvalue."""
    r = math.sqrt(rng.gammavariate(1.5, 2.0))
    p = (x-r)**2 / (2*(x*x+r*r))
    return (x, r if rng.random() < p else -r)


def retain_gue(x, y, rng):
    """Choose a singleton from the unordered two-point GUE."""
    if x == y:
        raise ValueError("Expected distinct real eigenvalues")
    return x if rng.random() < y*y/(x*x+y*y) else y


def matching_probabilities(theta):
    """Probabilities in the order 12|34, 13|24, 14|23 of Figure 3."""
    if len(theta) != 4 or not all(math.isfinite(v) for v in theta):
        raise ValueError("Expected four finite angles in radians")
    t = [v % math.tau for v in theta]
    c = [math.cos(t[0]+v-sum(t)/2) for v in t[1:]]
    def weight(z):
        return math.fsum(w*math.prod(x**e for x,e in zip(z, index))
                         for index,w in COEFFICIENTS.items())/(3*DEN)
    return tuple(weight(c[i:]+c[:i]) for i in range(3))


def split_cue4(theta, rng):
    """Return two dependent, exchangeably labeled pairs of input angles."""
    pair = rng.choices(MATCHINGS, weights=matching_probabilities(theta))[0]
    return tuple(tuple(theta[j] for j in rng.sample(edge, 2))
                 for edge in rng.sample(pair, 2))


if __name__ == "__main__":
    rng = random.Random(20261214)
    x = rng.gauss(0,1)
    y = insert_gue(x,rng)
    print("GUE input, enlarged pair, reverse draw:", x, y, retain_gue(*y,rng))
    angles = (20,65,155,260)
    t = tuple(map(math.radians, angles))
    ps = matching_probabilities(t)
    assert tuple(round(v,4) for v in ps) == (0.0964,0.6126,0.2910)
    print("Matching probabilities for Figure 3:", ps)
    def mapped(indices, indices_pattern):
        return frozenset(frozenset(indices[j] for j in edge) for edge in indices_pattern)
    table = {}
    for perm in itertools.permutations(range(4)):
        z = tuple(t[i]+0.37+2*math.pi*(i==1) for i in perm)
        prob = matching_probabilities(z)
        for indices_pattern,p in zip(MATCHINGS,prob):
            key = mapped(perm, indices_pattern)
            assert abs(table.setdefault(key,p)-p) < 1e-12
        assert abs(sum(prob)-1)<1e-12 and min(prob)>1/18
    print("All 24 label permutations, rotations and a lift change agree.")
    print("One split of the example (degrees):",
          [[round(math.degrees(t)) for t in pair] for pair in split_cue4(t, rng)])
