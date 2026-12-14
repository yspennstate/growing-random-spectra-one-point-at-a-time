"""First-hit deletion and insertion on uniform eighth roots, ranks 2 and 3.

Run with Python 3, NumPy and SciPy. The finite projection laws and clock
identities are exact mathematical statements. ODE solves, root finding and
probabilities below use floating point and give approximate samples only.
The finite model is distinct from continuous CUE. No mesh limit is used.
"""
from itertools import combinations
import numpy as np
from scipy.integrate import solve_ivp

N = 8
z = np.exp(2j * np.pi * np.arange(N) / N)
sites = np.arange(1, N)                    # rotate the first hit to index 0
base = abs(z[sites] - 1)**2                # transfer the pin to the measure
chord2 = abs(z[sites, None] - z[sites])**2
a, b = np.array(list(combinations(range(N-1), 2))).T


def rates(H):
    """Second race: constant vs linear. H is integrated upper hazard."""
    mass = base * np.exp(-H)
    mu = mass / mass.sum()
    center = mu @ z[sites]
    dist2 = abs(z[sites] - center)**2
    return (mu @ dist2) / dist2, mu


def couple(config, rng):
    """Insert into a pair or delete from a triple. Indices are zero based."""
    points = list(config)
    insert = len(points) == 2
    if len(points) not in (2, 3) or len(set(points)) != len(points) or not set(points) <= set(range(N)):
        raise ValueError("Expected two or three distinct root indices")
    # First upper rate 2, lower rate 3. Both totals are 6 and the
    # winner is uniform. Its time changes the measure by a scalar only.
    pin = points.pop(rng.integers(len(points)))
    active = (np.array(points) - pin) % N - 1
    E = rng.exponential()

    # Invert the sum of the active cumulative hazards, then mark by rate.
    def gap(t, H):
        return H[active].sum() + insert * t - E

    gap.terminal = True
    t0, H = 0., np.zeros(N-1)
    while True:
        sol = solve_ivp(lambda t, h: rates(h)[0], (t0, 2*t0+1), H,
                        events=gap, rtol=1e-10, atol=1e-12)
        if not sol.success:
            raise RuntimeError(sol.message)
        t0, H = sol.t[-1], sol.y[:, -1]
        if sol.status == 1:
            break
    v, mu = rates(H)
    if insert:                             # remaining lower point is forced
        weights = mu * chord2[active[0]]  # transfer the second pin too
        points.append((pin + rng.choice(sites, p=weights/weights.sum())) % N)
    else:
        p = v[active]
        points = [rng.choice(points, p=p/p.sum())]
    return tuple(sorted(map(int, [pin] + points)))


def check(T=20.):
    """Compare every joint mass in both directions after the common pin."""
    m = N-1
    upper = base[a]*base[b]*abs(z[sites[a]]-z[sites[b]])**2
    upper /= upper.sum()
    lower = base / base.sum()

    def rhs(t, state):
        H = state[:m]
        v, mu = rates(H)
        # Integrate joint densities of (unordered pair, retained member).
        up = upper * np.exp(-H[a]-H[b]) * [v[a], v[b]]
        first = lower * np.exp(-H-t) * (1+v)
        extra = chord2 * mu
        extra /= extra.sum(axis=1, keepdims=True)
        down = np.array([first[a]*extra[a, b], first[b]*extra[b, a]])
        return np.r_[v, up.ravel(), down.ravel()]

    sol = solve_ivp(rhs, (0., T), np.zeros(m+4*len(a)), method="DOP853",
                    rtol=1e-11, atol=1e-14)
    if not sol.success:
        raise RuntimeError(sol.message)
    up, down = sol.y[m:, -1].reshape(2, 2, -1)
    kept = np.bincount(np.r_[a, b], weights=up.ravel(), minlength=m)
    err = max(abs(up-down).max(), abs(kept-lower).max(),
              abs(down.sum(axis=0)-upper).max())
    print(f"Post-pin pairs {len(a)}, marked outcomes {up.size}")
    print(f"Exact bound on omitted probability per race exp(-T) = {np.exp(-T):.3g}")
    print(f"Max observed joint or marginal discrepancy = {err:.3g}")
    if err > np.exp(-T) + 1e-9:
        raise AssertionError("Numerical consistency check failed")


if __name__ == "__main__":
    check()
    rng = np.random.default_rng(2026)
    for config in [(0, 2, 5), (0, 2)]:
        result = couple(config, rng)
        print(f"{config} -> {result}")
        assert len(result) + len(config) == 5 and len(set(result) & set(config)) == 2
    for size in (2, 3):
        for config in combinations(range(N), size):
            result = couple(config, rng)
            assert len(set(result)) == 5-size and len(set(result) & set(config)) == 2
    print("Inclusion checked for all 28 pair and 56 triple inputs (one draw each)")
