"""Control a declared family only. Order of the input is preserved."""
import math


def adjust_p(values, method="holm"):
    if method not in ("holm", "bh"):
        raise ValueError("adjustment 须为 holm 或 bh")
    ps = [float(p) for p in values]
    if not all(math.isfinite(p) and 0 <= p <= 1 for p in ps):
        raise ValueError("p 值非法")
    m = len(ps)
    result = [None] * m
    order = sorted(range(m), key=ps.__getitem__)
    if method == "holm":
        prev = 0.
        for i, idx in enumerate(order):
            prev = max(prev, min(1., ps[idx] * (m-i)))
            result[idx] = prev
    else:
        prev = 1.
        for i in reversed(range(m)):
            idx = order[i]
            prev = min(prev, ps[idx]*m/(i+1))
            result[idx] = prev
    return result
