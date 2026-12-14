"""Exact short-window and small-grid certificates. Keep check_matching.py alongside."""
from collections import defaultdict
from fractions import Fraction as F
from itertools import combinations

from check_matching import DEN, angles, check, collect, density, multiply, score


def add(*polys):
    return collect(item for p in polys for item in p.items())


def scale(c, p):
    return {e: c*v for e, v in p.items()}


def mul(p, *others):
    for q in others:
        p = multiply(p, q)
    return p


def triple():
    # Hold the first angle at zero. Exponents refer to angles two and three.
    one = {(0, 0): 1}

    def cosine(i, j):
        return {(i, j): F(1, 2), (-i, -j): F(1, 2)}

    x, y, z = cosine(1, 0), cosine(0, 1), cosine(1, -1)

    def minus(t):
        return add(one, scale(-1, t))

    def lines(a, b, c):
        def correction(t):
            return mul(add(one, t), add(a, scale(-1, t)),
                       add(a, t, scale(F(-6, 5), one)))
        return (add(scale(5, one), scale(-3, a), scale(-1, b),
                    scale(-1, c), scale(2, mul(b, c))), correction(b), correction(c))

    def select(a, b, c):
        return scale(F(1, 12), mul(add(one, a), add(*lines(a, b, c))))

    check(add(select(x,y,z), select(y,z,x), select(z,x,y)) == one, "normalization")
    xx = mul(x, x)
    correction = add(scale(F(1, 2), xx), scale(F(-3, 4), x), scale(F(-1, 8), one))
    expected = [add(scale(F(25, 4), one), scale(F(3, 2), x), scale(-1, xx)),
                correction, correction]
    actual = []
    for p in lines(x,y,z):
        weighted = mul(minus(y), minus(z), p)
        actual.append({e:v for e,v in weighted.items() if e[1] == 0})
    check(actual == expected and add(*actual) == scale(6, one), "three averages")

    # Fix the output order 1,2,3. Its endpoints are 1,3 (cosine y).
    joint = scale(4, mul(minus(x), minus(y), minus(z), select(y,x,z)))
    for keep, target in [(lambda i,j: j == 0, minus(x)),
                         (lambda i,j: i == 0, minus(cosine(0,2))),
                         (lambda i,j: i+j == 0, minus(z))]:
        check({e:v for e,v in joint.items() if keep(*e)} == target, "pair Fourier law")
    print("CUE3 normalization, three weighted averages, and all ordered pair laws verified")


# Represent a+b*sqrt(5) by (a,b). All other grid values are rational.
def times(u, v):
    a,b = u
    c,d = v
    return a*c+5*b*d, a*d+b*c


def grid(n):
    zero, one = (0,0), (1,0)
    lengths = {4: [(2,0),(4,0)], 5: [(F(5,2),F(-1,2)), (F(5,2),F(1,2))],
               6: [(1,0),(3,0),(4,0)]}[n]

    def law(sites):
        mass = (F(1,n**len(sites)),0)
        for i,j in combinations(sites,2):
            mass = times(mass, lengths[min(j-i,n+i-j)-1])
        return mass

    table = {(): [(1,0),(2,0),(1,0)], (0,): [(4,-1),(4,1),(2,0)],
             (0,1): [(2,0),(4,0),(2,0)], (0,2): [(1,0),(6,0),(1,0)],
             (0,3): [(1,0),(3,0),(4,0)]}
    sites = range(n)
    marginal = defaultdict(lambda: zero)
    for occupied in combinations(sites,4):
        rotations = []
        for shift in sites:
            holes = tuple(sorted((i+shift)%n for i in sites if i not in occupied))
            if holes in table:
                rotations.append((shift,holes))
        check(rotations, "missing rotation")
        for shift,holes in rotations:
            a,b,c,d = [(i-shift)%n for i in sites if i not in holes]
            row = table[holes]
            den = sum(u for u,v in row)
            check(sum(v for u,v in row) == 0 and all(u>0 and u*u>=5*v*v for u,v in row),
                  "matching probabilities")
            base = times(law(occupied), (F(1,2*den*len(rotations)),0))
            for weight, edges in zip(row, [((a,b),(c,d)), ((a,c),(b,d)), ((a,d),(b,c))]):
                u,v = times(base,weight)
                for edge in edges:  # fair assignment makes both pair laws identical
                    key = tuple(sorted(edge))
                    s,t = marginal[key]
                    marginal[key] = s+u,t+v
    target = {pair: law(pair) for pair in combinations(sites,2)}
    check(tuple(map(sum, zip(*target.values()))) == one and marginal == target,
          "grid pair law")
    print("CUE4 grid N=%d verified for all %d pair masses" % (n,len(target)))


def aliasing():
    joint = angles(multiply(density(), score()))
    for n, target in [(4,F(-4183,7068)), (5,F(-2435337,4825088)), (6,F(-3651761,7237632))]:
        coeff = sum(v for (a,b,c,d),v in joint.items()
                    if (a-1)%n == (b+1)%n == c%n == d%n == 0)
        check(coeff == DEN*target, "aliased separation frequency")
        print("Degree-six score on grid N=%d has first coefficient %s" % (n,target))


if __name__ == "__main__":
    triple()
    aliasing()
    for size in (4,5,6):
        grid(size)
