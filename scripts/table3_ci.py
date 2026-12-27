"""95% bootstrap intervals of the group-average word accuracy of every model in Table 3.

Same scheme as bootstrap_ci.py: each dataset is resampled with replacement (2000 resamples, seed 0, the
same indices for every model), the group average is the unweighted mean over its datasets, and the
interval runs from the 2.5th to the 97.5th percentile of the resampled averages.
Writes results/table3_ci.json: {model: {tier: [mean, lo, hi]}}.
"""
import json
import os

import numpy as np

import paper_data as pd
from paper_v2_extras import DROP, REAL, _rows

B = 2000


def main():
    data = pd.load()
    rows = pd.load_rows()
    for m in REAL:
        rows.update(_rows(os.path.join(pd.ROOT, "predictions_realpairs", m + ".jsonl")))
    data["scores"].update(pd.compute({k: list(v) for k, v in rows.items() if k[0] in REAL}))
    models = [m for m in pd.available(data) if m not in DROP] + list(REAL)
    rng = np.random.default_rng(0)
    out = {m: {} for m in models}
    for tier, sets in pd.TIERS.items():
        avgs = {m: np.zeros(B) for m in models}
        for ds in sets:
            arr = {m: np.array([pd.alnum(p) == pd.alnum(t) for _, p, t in sorted(rows[(m, ds)])], dtype=float)
                   for m in models}
            n = {len(a) for a in arr.values()}
            assert len(n) == 1, (tier, ds, n)  # every model scored on the same images
            n = n.pop()
            idx = rng.integers(0, n, size=(B, n))
            for m in models:
                avgs[m] += 100 * arr[m][idx].mean(1) / len(sets)
        for m in models:
            mean = pd.tier_avg(data, m, tier)
            lo, hi = np.percentile(avgs[m], [2.5, 97.5])
            assert lo <= mean <= hi, (m, tier, mean, lo, hi)
            out[m][tier] = [float(mean), float(lo), float(hi)]
    json.dump(out, open(os.path.join(pd.RESULTS, "table3_ci.json"), "w"), indent=1)
    half = [(h - l) / 2 for v in out.values() for _, l, h in v.values()]
    skew = max(abs((h - mu) - (mu - l)) for v in out.values() for mu, l, h in v.values())
    print(f"{len(models)} models; half-width {min(half):.2f} to {max(half):.2f}; max asymmetry {skew:.2f}")
    for m in models:
        print(pd.DISPLAY.get(m, REAL.get(m, m)), {t: f"{v[0]:.1f}+-{(v[2] - v[1]) / 2:.1f}" for t, v in out[m].items()})


if __name__ == "__main__":
    main()
