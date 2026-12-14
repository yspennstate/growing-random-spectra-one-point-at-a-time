"""Exact CUE4 matching certificates. Run with Python 3.8+ (standard library)."""

from collections import defaultdict
from fractions import Fraction as F
from itertools import combinations, product
from math import comb, prod

DEN = 75392
INDICES = "011 022 101 103 105 200 202 204 211 213 301 303 312 400 402 411 501 600"
WEIGHTS = (-2175, 1605, 67146, 74062, -62746, -41230, 3534, -29450, 62434,
           8246, -124868, 10602, 49476, 3534, 50654, -60078, 57722, 9424)


def check(condition, message):
    if not condition:
        raise AssertionError(message)


def collect(terms):
    result = defaultdict(int)
    for exp, value in terms:
        result[exp] += value
    return {exp: value for exp, value in result.items() if value}


def multiply(p, q):
    return collect((tuple(i+j for i, j in zip(e, f)), c*d)
                   for e, c in p.items() for f, d in q.items())


def basis(index):
    a, b, c = map(int, index)
    return collect([((a,b,c), 1), ((a,c,b), 1), ((b,a,c), -1), ((b,c,a), -1)])


def symmetry(p, constant):
    check(all(sum(e) % 2 == 0 for e in p), "lift invariance")
    check(p == {(a,c,b): v for (a,b,c), v in p.items()}, "exchange y and z")
    cyclic = collect((e[k:]+e[:k], v) for e, v in p.items() for k in range(3))
    check(cyclic == ({(0,0,0): 3*constant} if constant else {}), "cyclic sum")


def score():
    indices = INDICES.split()
    check(len(indices) == len(WEIGHTS), "coefficient count")
    terms = [((0,0,0), DEN)]
    for index, w in zip(indices, WEIGHTS):
        terms.extend((e, w*v) for e, v in basis(index).items())
    p = collect(terms)  # numerator of P
    symmetry(p, DEN)
    check(max(map(sum, p)) == 6, "total degree")
    return p


def bernstein(p):
    # Columns are the degree-six Bernstein coefficients of (h+t)^a,
    # scaled by 60, the lcm of the binomial coefficients in row six.
    rows = [[sum(comb(a,j)*h**(a-j)*comb(i,j)*(60//comb(6,j))
                 for j in range(a+1)) for a in range(7)]
            for h in (-1,0) for i in range(7)]
    minimum = min(sum(v*x[a]*y[b]*z[c] for (a,b,c), v in p.items())
                  for x,y,z in product(rows, repeat=3))
    bound = F(minimum, DEN*60**3)
    check(bound == F(1202539, 6785280), "Bernstein bound")
    print("Minimum of 2744 Bernstein coefficients of P =", bound)


def density():
    q = {(0,0,0): F(8,3)}
    for i,j in combinations(range(3), 2):
        diff = {e: (1 if k == i else -1)
                for k,e in enumerate([(1,0,0), (0,1,0), (0,0,1)]) if k in (i,j)}
        q = multiply(q, multiply(diff, diff))
    return q


def moment(a, r):
    return F(comb(a, (a+r)//2), 2**a) if r <= a and (a+r)%2 == 0 else F(0)


def fourier(p, r):
    return sum(v*moment(a,0)*moment(b,r)*moment(c,r)
               for (a,b,c),v in p.items())


def angles(p):
    # Expand cosines in the four original phases. For half-sum
    # frequencies u,v,w, each displayed component is twice a frequency.
    def terms():
        for (a,b,c), value in p.items():
            for i,j,k in product(range(a+1), range(b+1), range(c+1)):
                u,v,w = a-2*i, b-2*j, c-2*k
                twice = (u+v+w, u-v-w, v-u-w, w-u-v)
                check(all(t%2 == 0 for t in twice), "integral frequencies")
                yield tuple(t//2 for t in twice), (
                    value*F(comb(a,i)*comb(b,j)*comb(c,k), 2**(a+b+c)))
    return collect(terms())


def grids(p, q):
    # Independently recover the ordered density from squared chord lengths.
    zero = (0,0,0,0)
    vandermonde = {zero: F(1,24)}
    for i,j in combinations(range(4), 2):
        e = tuple(int(k==i)-int(k==j) for k in range(4))
        vandermonde = multiply(vandermonde, {zero: 2, e: -1, tuple(-t for t in e): -1})
    check(vandermonde == angles(q), "CUE4 density identity")
    joint = multiply(vandermonde, angles(p))
    check(all(max(map(abs,e)) <= 6 for e in joint), "frequency bound")
    # On N roots, averaging a character kills frequencies outside N Z.
    # Thus for every N >= 7 both integrated frequencies must be zero.
    # N = 0 below denotes continuous Haar averaging without reduction.
    for n in (0, 4, 5, 6, 7, 8, 9, 11, 13, 17, 32):
        def reduce_frequency(t):
            return t % n if n else t
        target = {(0,0): DEN, (1,reduce_frequency(-1)): -DEN//2,
                  (reduce_frequency(-1),1): -DEN//2}
        for i,j,k,l in ((0,1,2,3), (2,3,0,1)):
            marginal = collect(((reduce_frequency(e[i]), reduce_frequency(e[j])), v)
                               for e,v in joint.items()
                               if reduce_frequency(e[k]) == reduce_frequency(e[l]) == 0)
            check((marginal == target) == (n == 0 or n >= 7), "marginal at N = %d" % n)
    print("This particular score fails on grids of sizes 4, 5, 6")
    print("Both pair laws verified for Haar and root grids of sizes 7, 8, 9, 11, 13, 17, 32")


def rref(matrix):
    rows = [list(map(F, row)) for row in matrix]
    pivot = 0
    for j in range(len(rows[0])):
        k = next((i for i in range(pivot, len(rows)) if rows[i][j]), None)
        if k is None:
            continue
        rows[pivot], rows[k] = rows[k], rows[pivot]
        rows[pivot] = [t/rows[pivot][j] for t in rows[pivot]]
        for i, row in enumerate(rows):
            if i != pivot:
                rows[i] = [v-row[j]*w for v,w in zip(row, rows[pivot])]
        pivot += 1
    return rows[:pivot]


def obstruction(q):
    polynomials = [basis(index) for index in "101 200 103 202 211 301 400".split()]
    for p in polynomials:
        symmetry(p, 0)
    exponents = [e for e in product(range(6), repeat=3) if sum(e) in (0,2,4)]
    # The y,z-symmetric space has one coordinate per swap orbit.
    # Cyclic averaging maps onto the fully symmetric space.
    dimension = (sum(b <= c for a,b,c in exponents)
                 - len({tuple(sorted(e)) for e in exponents}))
    rank = len(rref([[p.get(e, 0) for e in exponents] for p in polynomials]))
    check(dimension == rank == len(polynomials) == 7, "basis completeness")
    lhs = [multiply(q, p) for p in polynomials]
    equations = [[fourier(p, r) for p in lhs] +
                 [F(-1,2)*(r==1) - fourier(q,r)] for r in range(1,6)]
    reduced = rref(equations)
    expected = [[110,0,0,0,339,-312,363,320], [0,110,0,0,-102,16,121,40],
                [0,0,11,0,-80,71,-66,-48], [0,0,0,11,-40,30,-33,-24]]
    check(reduced == rref(expected) and len(reduced) == 4, "moment equations")
    points = [(7,-8,-4), (7,-5,-4), (7,-4,-4), (7,0,8)]
    weights = [1500966192, 15017640, 241829561, 110856735]
    check(all(w > 0 for w in weights) and all(abs(t) <= 8 for x in points for t in x),
          "positive test on cube")
    def evaluate(p, x):
        return sum(v*prod(F(t,8)**a for t,a in zip(x,e)) for e,v in p.items())
    # Use a negative last column for the constant, matching A c = b.
    test = [sum(w*evaluate(p,x) for w,x in zip(weights,points)) for p in polynomials]
    test.append(-sum(weights))
    for i,row in enumerate(reduced):
        test = [v-test[i]*w for v,w in zip(test,row)]
    check(test == [0]*7 + [F(1706342859,64)], "four-point obstruction")
    print("Degree at most five forces a positive weighted sum of P values to equal", -test[-1])


def main():
    p, q = score(), density()
    bernstein(p)
    joint = multiply(q, p)
    check(max(map(sum, joint)) == 12, "Fourier cutoff")
    coefficients = [fourier(joint, r)/DEN for r in range(7)]
    check(coefficients == [1, F(-1,2), 0, 0, 0, 0, 0], "separation law")
    print("Separation frequencies 0 through 6 =", ", ".join(map(str, coefficients)))
    grids(p, q)
    obstruction(q)


if __name__ == "__main__":
    main()
