# SPDX-License-Identifier: MIT
from math import exp, log, inf, isclose
from random import Random

def direct(scores, vals, dim):
    if not scores: return -inf, [0.0]*dim
    m=max(scores)
    w=[exp(s-m) for s in scores]
    z=sum(w)
    return m+log(z), [sum(p*v[d] for p,v in zip(w,vals))/z for d in range(dim)]

def merge(parts, dim):
    live=[(s,v) for s,v in parts if s != -inf]
    if not live: return -inf, [0.0]*dim
    m=max(s for s,_ in live)
    p=[exp(s-m) for s,_ in live]
    z=sum(p)
    return m+log(z),[sum(q*v[d] for q,(_,v) in zip(p,live))/z for d in range(dim)]

if __name__=='__main__':
    rng=Random(85)
    for n in [0,1,2,3,31,128,1025]:
        for dim in [1,7,64]:
            s=[rng.uniform(-2000,2000) for _ in range(n)]
            v=[[rng.uniform(-1,1) for _ in range(dim)] for _ in s]
            for step in [1,3,32,160]:
                ls,vs=direct(s,v,dim)
                lm,vm=merge([(-inf,[float('nan')]*dim)]+[direct(s[i:i+step],v[i:i+step],dim) for i in range(0,n,step)],dim)
                assert lm==ls or isclose(lm,ls,abs_tol=1e-10)
                assert all(isclose(x,y,rel_tol=1e-10,abs_tol=1e-10) for x,y in zip(vs,vm))
    print('PASS: 84 deterministic slice/dimension cases for CPU oracle')
