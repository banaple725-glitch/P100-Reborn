"""Optional host-side layout for replicated expert matrices.

No sample tokens are required. Each layer uses the correlation of its
FP32 routing rows as a proxy for joint selection, not as a routing rule.
Only the immutable physical storage order changes. The 256-way logits,
Top-K and ordered reductions always use the original logical IDs.
"""
def spread(router, parts):
    import numpy as np
    n, width = router.shape
    if parts < 2 or parts > n or width < 1:
        raise ValueError("expert dimensions")
    rows = np.asarray(router, dtype=np.float64)
    if not np.all(np.isfinite(rows)):
        raise ValueError("nonfinite router")
    # A component common to every logit cannot change Top-K.
    rows = rows - rows.mean(axis=0)
    scale = np.linalg.norm(rows, axis=1)
    unit = rows / np.maximum(scale, 1e-30)[:, None]
    sim = unit @ unit.T
    # Positive correlations matter most in the extreme upper tail.
    costs = np.maximum(0.0, sim)**2
    np.fill_diagonal(costs, 0.)
    initial = (np.arange(n)*parts)//n
    limits = np.bincount(initial, minlength=parts)
    which = np.full(n, -1)
    sums = np.zeros((n, parts))
    sizes = np.zeros(parts, dtype=int)
    # First place rows with many strong positive neighbours.
    for i in np.argsort(-costs.sum(axis=1), kind='stable'):
        best = min((sums[i,j], sizes[j]/limits[j], j) for j in range(parts) if sizes[j]<limits[j])[2]
        which[i]=best
        sizes[best]+=1
        sums[:,best]+=costs[:,i]
    # Pairwise swaps preserve every capacity and stop at a local minimum.
    while True:
        delta = sums[:,which]-sums[np.arange(n),which,None]
        delta = delta+delta.T-2*costs
        delta[which[:,None]==which]=np.inf
        i,j = np.unravel_index(delta.argmin(),delta.shape)
        if delta[i,j]>=-1e-10:
            break
        a,b = which[i],which[j]
        sums[:,a]+=costs[:,j]-costs[:,i]
        sums[:,b]+=costs[:,i]-costs[:,j]
        which[i],which[j]=b,a
    order = np.argsort(which, kind='stable')
    assert np.all(which[order]==initial)
    def cost(groups):
        return float(costs[groups[:,None]==groups].sum()/2)
    return order.tolist(), {'initial':cost(initial),'assigned':cost(which),'parts':int(parts)}
