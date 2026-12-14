"""Direct ordered-array test of the conditional estimates used in the stopping bound."""
from itertools import product,combinations
from math import factorial
import numpy as np
from scipy.special import roots_hermitenorm, softmax
rng=np.random.default_rng(1849)
cases=0
for n in (1,2,3):
    m=n+1
    N=6
    z,mass=roots_hermitenorm(N)
    mass=mass/mass.sum()
    def tuples(d):
        return np.array(list(product(range(N),repeat=d)),int)
    x=tuples(n)
    y=tuples(m)
    children=np.array([np.ravel_multi_index(np.delete(y,i,1).T,(N,)*n) for i in range(m)]).T
    def density(arr):
        v=z[arr]
        out=np.ones(len(arr))
        for i,j in combinations(range(arr.shape[1]),2):
            out*=abs(v[:,i]-v[:,j])**2
        return out/np.prod([factorial(j) for j in range(arr.shape[1]+1)])
    Q=density(y)
    wn=mass[x].prod(axis=1)
    def median(arr):
        ids=np.argsort(arr)
        return arr[ids[np.argmax(np.cumsum(wn[ids])>=.5)]]
    def sym():
        return rng.normal(0,2,len(x))[np.ravel_multi_index(np.sort(x,axis=1).T,(N,)*n)]
    for _ in range(5):
        f=sym()
        g=sym()
        p=softmax(f[children],axis=1)
        q=softmax(g[children],axis=1)
        rdiff=(m*Q*(p[:,-1]-q[:,-1])).reshape(-1,N)@mass
        score=np.clip((f-g)-median(f-g),-1,1)
        d=np.ptp(score[children],axis=1)
        om=Q*q.min(axis=1)**2
        H={}
        for k in range(n+1):
            row=N**k
            l=np.prod(mass[tuples(n-k)],axis=1)
            u=np.prod(mass[tuples(m-k)],axis=1)
            lower=lambda arr: arr.reshape(row,-1)@l
            upper=lambda arr: arr.reshape(row,-1)@u
            J=lower(abs(score))
            E=(m-k)/m*lower(abs(rdiff))
            h=np.sqrt(upper(Q**2))
            for j in range(k):
                E+=h*np.sqrt([H[tuple(np.delete(t,j))] for t in tuples(k)])
            assert np.all(upper(om*d*d)<=3*E+1e-11)
            D=upper(d)
            assert np.all(D**2<=7*upper((np.repeat(E+1e-14,len(u)))/(np.repeat(E+1e-14,len(u))+om))+1e-10)
            for index,t in enumerate(tuples(k)):
                H[tuple(t)]=J[index]
                rhs=(min(H[tuple(np.delete(t,j))] for j in range(k))+D[index]) if k else 2*n*D[index]
                assert J[index]<=rhs+1e-11
                cases+=1
print('Passed',cases,'ordered conditional comparisons on a discrete Gaussian grid.')
