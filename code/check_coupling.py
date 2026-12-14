"""Finite quadrature checks for the nested spectrum iteration.

Run with Python 3, NumPy, SciPy. These are finite tests, not an implementation
of the continuum stopping certificate. Densities here are on unordered sets.
"""
from itertools import combinations
from math import factorial, prod
import numpy as np
from scipy.special import roots_hermitenorm, roots_laguerre, eval_hermitenorm, logsumexp


def grid(law):
    if law == "GUE":
        z, mass = roots_hermitenorm(16)
        return z, mass / np.sqrt(2*np.pi)
    if law == "CUE":
        return np.exp(2j*np.pi*np.arange(17)/17), np.ones(17)/17
    radius2, mass = roots_laguerre(3)
    phases = np.exp(2j*np.pi*np.arange(8)/8)
    return np.outer(np.sqrt(radius2),phases).reshape(-1), np.repeat(mass/8,8)


def run(law, n, steps=300):
    z, mass = grid(law)
    m = n+1
    def h(j):
        return 1 if law == "CUE" else factorial(j)
    def distribution(k):
        idx = np.array(list(combinations(range(len(z)), k)))
        values = z[idx]
        delta2 = prod((abs(values[:,i]-values[:,j])**2
                      for i,j in combinations(range(k), 2)))
        probs = mass[idx].prod(axis=1)*delta2/prod(h(j) for j in range(k))
        assert abs(probs.sum()-1) < 1e-12
        return idx, probs
    X, P = distribution(n)
    Y, Q = distribution(m)
    index = {tuple(row):i for i,row in enumerate(X)}
    sub = np.array([[index[tuple(row[:i]+row[i+1:])] for i in range(m)]
                    for row in Y.tolist()])
    def aggregate(weights):
        return np.bincount(sub.ravel(), weights.ravel(), minlength=len(P))
    # Each edge has Q(Y)/P(X) = mass(t) |q_X(t)|^2 / h_n.
    old = z[X[sub]]
    new = z[Y]
    edge = mass[Y]*np.prod(abs(old-new[:,:,None])**2,axis=2)/h(n)
    assert np.allclose(edge, Q[:,None]/P[sub], rtol=2e-12, atol=0)
    H = aggregate(edge)
    assert abs(P@H-m) < 2e-12 and H.min() >= 1-1e-11
    # Signed Laplace ratios and two auxiliary checks on the strict cut inequality.
    poly = eval_hermitenorm(n,new) if law == "GUE" else new**n
    L = poly/np.prod(new[:,:,None]-old,axis=2)
    assert np.max(abs(L.sum(axis=1)-1)) < 1e-10
    rng = np.random.default_rng(417+n)
    for _ in range(20):
        A = rng.random(len(P)) < 0.43
        hits = A[sub]
        B = hits.any(axis=1)
        defect = B.astype(float)-(hits*L).sum(axis=1)
        assert Q[B].sum()-P[A].sum()+1e-11 >= Q@(abs(defect)**2)
    # R_k is the lower distribution after deleting according to score f.
    f = np.zeros_like(P)
    for k in range(steps+1):
        v = f[sub]
        denom = logsumexp(v,axis=1)
        W = np.exp(v-denom[:,None])
        R = aggregate(Q[:,None]*W)
        tv = np.abs(P-R).sum()/2
        dual = Q@denom - P@f
        assert dual > -1e-11
        if k:
            assert dual <= last_dual - last_kl + 2e-11
        else:
            start = tv
        # Check pointwise inequality used to propagate the error bound.
        a = rng.normal(0,1.5,len(P))
        other = v + a[sub]
        V = np.exp(other - logsumexp(other,axis=1)[:,None])
        clipped = np.clip(a[sub]-np.median(a),-1,1)
        d = np.ptp(clipped,axis=1)
        assert np.all(((V-W)*clipped).sum(axis=1)+2e-13 >= W.min(axis=1)**2*d**2/3)
        last_dual, last_kl = dual, P@np.log(P/R)
        f += np.log(P/R)
    # The distribution of the deleted point has to equal |phi_n|^2 d rho.
    removed = np.bincount(Y.ravel(),(Q[:,None]*W).ravel(),minlength=len(z))
    phi = eval_hermitenorm(n,z) if law == "GUE" else z**n
    err = abs(removed-mass*abs(phi)**2/h(n)).sum()/2
    assert err <= n*tv+1e-11
    assert tv < start + 1e-11
    print(f"{law:<8}{n} -> {m}   {len(Y):6}     {start:.3e}    {tv:.3e}    {err:.3e}   {P@H:.6f}")


if __name__ == "__main__":
    print("Law     sizes     sets       TV(0)        TV(300)     point TV    E[H]")
    for law in ["GUE","CUE","Ginibre"]:
        for n in [1,2,3]:
            run(law,n)
