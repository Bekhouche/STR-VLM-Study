"""Scores of Qwen3-VL-32B-Instruct-FP8 (classic, harder and Union14M tiers) next to the smaller Qwen3-VL models
and the best specialized models, with the paper's metric, restoration rate and paired bootstrap intervals.

Output: results/qwen3vl32b_metrics.json
"""
import json

import numpy as np

import paper_data as pd

BIG = "Qwen3-VL-32B-Instruct-FP8"
REF = ["Qwen3-VL-2B-Instruct", "Qwen3-VL-8B-Instruct", "Qwen2.5-VL-7B-Instruct", "InternVL3-8B-hf",
       "GOT-OCR-2.0-hf", "CLIP4STR-B-STR", "PARSeq-STR", "MAERec-B-STR"]
B = 2000

rows = pd.load_rows()
scores = pd.compute({k: v for k, v in rows.items() if k[0] in [BIG] + REF})
pairs = pd.full_words(rows)
out = {"per_dataset": {}, "tiers": {}, "restoration": {}, "completion": {}, "empty": {}, "bootstrap": {}}

for m in [BIG] + REF:
    out["per_dataset"][m] = {d: round(v["acc"], 2) for d, v in scores.get(m, {}).items()}
    for tier in ("classic", "harder", "u14m"):
        sets = pd.TIERS[tier]
        if all(d in scores.get(m, {}) for d in sets):
            out["tiers"].setdefault(m, {})[tier] = round(sum(scores[m][d]["acc"] for d in sets) / len(sets), 2)
    out["restoration"][m] = pd.restoration_rate(rows, m, pairs)
    out["completion"][m] = pd.completion_rate(rows, m)
    items = [p for (mm, d), it in rows.items() if mm == m for _, p, _ in it]
    out["empty"][m] = 100 * sum(not pd.alnum(p) for p in items) / max(len(items), 1)

# share of the incomplete crops restored to the full word (denominator: all 1495 crops, as in the paper)
def restored_share(m):
    it = [(i, pd.alnum(p), pd.alnum(t)) for i, p, t in rows.get((m, "U14M-incomplete"), [])]
    return 100 * sum(i in pairs and p != t and p in pairs[i] for i, p, t in it) / len(it) if it else None
out["restored_share_of_crops"] = {m: restored_share(m) for m in [BIG] + REF}


def correct(m, ds):
    return np.array([pd.alnum(p) == pd.alnum(t) for _, p, t in sorted(rows[(m, ds)])], dtype=float)


rng = np.random.default_rng(0)
for tier, others in {"classic": ["Qwen3-VL-8B-Instruct", "Qwen2.5-VL-7B-Instruct", "CLIP4STR-B-STR", "PARSeq-STR"],
                     "harder": ["Qwen3-VL-8B-Instruct", "Qwen3-VL-2B-Instruct", "GOT-OCR-2.0-hf", "PARSeq-STR"],
                     "u14m": ["Qwen3-VL-8B-Instruct", "PARSeq-STR", "MAERec-B-STR", "CLIP4STR-B-STR"]}.items():
    sets = pd.TIERS[tier]
    if not all((BIG, d) in rows for d in sets):
        continue
    models = [BIG] + others
    avgs = {m: np.zeros(B) for m in models}
    for d in sets:
        arr = {m: correct(m, d) for m in models}
        n = len(arr[BIG])
        assert all(len(a) == n for a in arr.values()), d
        idx = rng.integers(0, n, size=(B, n))
        for m in models:
            avgs[m] += 100 * arr[m][idx].mean(1) / len(sets)
    lo, hi = np.percentile(avgs[BIG], [2.5, 97.5])
    out["bootstrap"][f"{tier}:{BIG}"] = [float(avgs[BIG].mean()), float(lo), float(hi)]
    for o in others:
        diff = avgs[BIG] - avgs[o]
        lo, hi = np.percentile(diff, [2.5, 97.5])
        out["bootstrap"][f"{tier}:{BIG}-{o}"] = [float(diff.mean()), float(lo), float(hi)]

print(json.dumps({k: v for k, v in out.items() if k != "per_dataset"}, indent=1))
for m in [BIG, "Qwen3-VL-8B-Instruct"]:
    print(m, out["per_dataset"][m])
json.dump(out, open(f"{pd.RESULTS}/qwen3vl32b_metrics.json", "w"), indent=1)
