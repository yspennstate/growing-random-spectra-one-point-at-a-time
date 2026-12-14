"""Exact finite checks of the weighted peak at x for delta = 1.

Run with Python 3. The squared weights are exp(-|z|^2) on the plane and
1 - |z|^2 on the disk. All coordinates and bounds are rational.
"""
from fractions import Fraction as F
from itertools import product


def check_pair(x, z):
    a, b = x
    c, d = z
    r, s = a*a + b*b, c*c + d*d
    assert max(r, s) <= F(1, 4)
    u, v = c-a, d-b
    h, change = u*u + v*v, s-r

    def peak_squared(scale):
        # p(z) = 1 + conj(x) * (z - x) / scale
        real = 1 + (a*u + b*v)/scale
        imag = (a*v - b*u)/scale
        return real*real + imag*imag

    # exp(change) >= 1 + change > 0 bounds the normalized squared
    # plane ratio from above without evaluating an exponential.
    plane = peak_squared(1)
    assert plane - 1 - change == -(1-r)*h
    plane_bound = plane/(1 + change)

    scale = 1-r
    disk = peak_squared(scale)
    weight = (1-s)/scale
    disk_ratio = disk*weight
    assert 1 - disk_ratio == (change**2 + (1-2*r)*h*weight)/scale**2

    # log(t) <= t - 1 on each positive polynomial or disk weight factor.
    # The same Gaussian decay holds for both normalized squared ratios.
    assert plane - 1 - change <= -F(3, 4)*h
    assert disk - 1 + weight - 1 == -(1-2*r)*h/scale**2
    assert disk - 1 + weight - 1 <= -F(3, 4)*h
    for ratio in (plane_bound, disk_ratio):
        assert 0 < ratio <= 1 and (ratio == 1) == (x == z), (x, z, ratio)


def main():
    if not __debug__:
        raise SystemExit("Run without -O so that assertions are checked.")
    coords = [F(i, 10) for i in range(-5, 6)]
    points = [(a, b) for a, b in product(coords, repeat=2)
              if a*a + b*b <= F(1, 4)]
    # Include near-diagonal points at the boundary and just inside it.
    tiny = F(1, 10**30)
    points.extend([(F(1, 2) - tiny, F(0)),
                   ((1 - tiny**2)/(2*(1 + tiny**2)), tiny/(1 + tiny**2))])
    for x, z in product(points, repeat=2):
        check_pair(x, z)
    print(f"Plane and disk peaks passed for {len(points)**2} ordered pairs each.")


if __name__ == "__main__":
    main()
