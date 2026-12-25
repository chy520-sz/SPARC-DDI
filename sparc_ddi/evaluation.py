"""Equal-width ECE and exact three-module Shapley decomposition."""

import numpy as np

GAME = ("Baseline", "A", "B", "AB", "C", "AC", "BC", "Sigmoid")
MET = ("AP", "F1", "Acc", "ECE15")


def reliability(p, y, k):
    confidence = p.max(1)
    good = p.argmax(1) == y
    bins = np.minimum((k * confidence).astype(int), k - 1)
    result = []
    for i in range(k):
        mask = bins == i
        result.append(
            dict(
                bin=i,
                lo=i / k,
                hi=(i + 1) / k,
                rows=int(mask.sum()),
                confidence=float(confidence[mask].mean()) if mask.any() else None,
                accuracy=float(good[mask].mean()) if mask.any() else None,
            )
        )
    error = sum(
        r["rows"] * abs(r["confidence"] - r["accuracy"]) for r in result if r["rows"]
    ) / len(y)
    return result, float(error)


def shapley(seed, scores):
    out = []
    for group in ("All", "Tail", "G3", "Missing"):
        for j, metric in enumerate(MET[:2]):
            v = np.array([scores[k][group][j] for k in GAME])
            ph = {}
            for i, key in zip((1, 2, 4), "ABC"):
                ph[key] = sum(
                    (v[m + i] - v[m]) * (1 / 6 if m.bit_count() == 1 else 1 / 3)
                    for m in range(8)
                    if not m & i
                )
            err = abs(sum(ph.values()) - (v[7] - v[0]))
            assert err < 1e-12
            for i, jj, key in [(1, 2, "AB"), (1, 4, "AC"), (2, 4, "BC")]:
                ph[key] = np.mean(
                    [v[m + i + jj] - v[m + i] - v[m + jj] + v[m] for m in (0, 7 - i - jj)]
                )
            out.append(
                dict(seed=seed, slice=group, metric=metric, **ph, gain=v[7] - v[0], error=err)
            )
    return out
