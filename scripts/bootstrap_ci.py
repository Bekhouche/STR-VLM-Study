"""Paired bootstrap 95% intervals for group-average word accuracy and for differences between models, with the
two-sided bootstrap p-value of each difference (twice the share of resamples on the minority side of 0).

Each dataset is resampled independently (same indices for both models), the group average is the
unweighted mean over its datasets, as in the paper. 2000 resamples, seed 0.
"""
import json

import numpy as np

import paper_data as pd

B, rng = 2000, np.random.default_rng(0)
rows = pd.load_rows()


def correct(model, ds):
    items = sorted(rows[(model, ds)])
    return np.array([pd.alnum(p) == pd.alnum(t) for _, p, t in items], dtype=float)


def boot(models, tier):
    """{model: (mean, lo, hi)} and the resampled averages, same resamples for every model."""
    sets = pd.TIERS[tier]
    avgs = {m: np.zeros(B) for m in models}
    for ds in sets:
        arr = {m: correct(m, ds) for m in models}
        n = len(next(iter(arr.values())))
        idx = rng.integers(0, n, size=(B, n))
        for m in models:
            avgs[m] += 100 * arr[m][idx].mean(1) / len(sets)
    return avgs


PAIRS = {
    "classic": [("CLIP4STR-B-STR", "Qwen2.5-VL-7B-Instruct"), ("PARSeq-STR", "MAERec-B-STR"),
                ("MAERec-B-STR", "Qwen2.5-VL-7B-Instruct"), ("CLIP4STR-B-STR", "GOT-OCR-2.0-hf"),
                ("ASTER-STR", "DAN-STR")],
    "harder": [("CLIP4STR-B-STR", "Qwen3-VL-2B-Instruct"), ("MGP-STR", "Qwen3-VL-2B-Instruct"),
               ("ABINet-STR", "Qwen3-VL-2B-Instruct"), ("PARSeq-STR", "GOT-OCR-2.0-hf"),
               ("MAERec-B-STR", "PARSeq-STR")],
    "u14m": [("MAERec-B-STR", "PARSeq-STR"), ("PARSeq-STR", "Qwen3-VL-8B-Instruct"),
             ("Qwen3-VL-8B-Instruct", "InternVL3-8B-hf"), ("GOT-OCR-2.0-hf", "CLIP4STR-B-STR")],
}
out = {}
for tier, pairs in PAIRS.items():
    models = sorted({m for p in pairs for m in p})
    avgs = boot(models, tier)
    half = []
    for m in models:
        lo, hi = np.percentile(avgs[m], [2.5, 97.5])
        half.append((hi - lo) / 2)
    print(f"[{tier}] CI half-width of a model average: {min(half):.2f} to {max(half):.2f} points")
    for a, b in pairs:
        d = avgs[a] - avgs[b]
        lo, hi = np.percentile(d, [2.5, 97.5])
        pval = min(1.0, 2 * min((d <= 0).mean(), (d >= 0).mean()))
        print(f"  {a} - {b}: {d.mean():+.2f}  95% CI [{lo:+.2f}, {hi:+.2f}]  p={pval:.4f}")
        out[f"{tier}:{a}-{b}"] = [float(d.mean()), float(lo), float(hi), float(pval)]
    out[f"{tier}:halfwidth"] = [float(min(half)), float(max(half))]
json.dump(out, open(f"{pd.RESULTS}/bootstrap_ci.json", "w"), indent=1)
