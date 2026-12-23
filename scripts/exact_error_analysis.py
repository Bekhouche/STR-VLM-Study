"""Exact-match error analysis for the models of the updated summary table (tab_summary_v2):
the board models without PARSeq, plus IGTR-PD, SMTR and SVTRv2-B (authors' code, predictions_realpairs).

Writes results/exact_analysis/:
  gt_composition.csv      share of ground-truth strings with spaces / punctuation / other non-alphanumeric symbols
  exact_u14m.csv          exact match (%) per Union14M category and model
  exact_errors.csv        per model and dataset: exact errors, how many become correct after alnum
                          normalization, and the error types
Definitions (strings lowercased first, as for Exact in the paper):
  alnum      keep [a-z0-9] only (word accuracy protocol)
  punct      ASCII punctuation (string.punctuation)
  other      any other character that is not [a-z0-9], space or ASCII punctuation (accents, symbols)
  error types, for exact errors whose alnum strings match (formatting only), from the multiset difference
  of the non-alphanumeric characters:
    missing_space        only spaces of the label are missing
    missing_punct        only punctuation/other symbols of the label are missing
    missing_space_punct  both missing, nothing extra
    extra_chars          the prediction only adds non-alphanumeric characters
    mixed_format         some missing and some extra (e.g. '-' read as ' ')
  wrong_alnum: the alphanumeric sequence itself is wrong (not fixed by normalization)
"""
import csv
import json
import os
import string
import sys
from collections import Counter

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import paper_data as pd  # noqa: E402

PUNCT = set(string.punctuation)
REAL = {"IGTR-u14m": "IGTR-PD", "SMTR-u14m": "SMTR", "SVTRv2-B-real": "SVTRv2-B"}
OUT = os.path.join(pd.RESULTS, "exact_analysis")
GROUPS = {"classic": pd.CLASSIC_BENCHMARKS, "harder": pd.HARD_BENCHMARKS, "u14m": pd.U14M_REPORTED}
TYPES = ["missing_space", "missing_punct", "missing_space_punct", "extra_chars", "mixed_format", "wrong_alnum"]


def kind(c):
    if c.isascii() and c.isalnum():
        return None
    return "space" if c == " " else "punct" if c in PUNCT else "other"


def error_type(p, t):
    if pd.alnum(p) != pd.alnum(t):
        return "wrong_alnum"
    np_ = Counter(c for c in p if kind(c))
    nt = Counter(c for c in t if kind(c))
    missing, extra = nt - np_, np_ - nt
    if missing and extra:
        return "mixed_format"
    if extra:
        return "extra_chars"
    if not missing:
        return "mixed_format"  # same characters, different order
    kinds = {kind(c) for c in missing}
    if kinds == {"space"}:
        return "missing_space"
    return "missing_punct" if "space" not in kinds else "missing_space_punct"


def load():
    rows = pd.load_rows()
    models = [(m, d) for m, d, _, _ in pd.MODELS if m != "PARSeq-STR"]
    data = {d: {ds: sorted(rows[(m, ds)]) for ds in pd.BOARD_DATASETS_STUDY} for m, d in models}
    for f, d in REAL.items():
        rr = {}
        for line in open(os.path.join(pd.ROOT, "predictions_realpairs", f + ".jsonl")):
            r = json.loads(line)
            rr.setdefault(r["dataset"], []).append((r["index"], r["prediction"], r["target"]))
        data[d] = {ds: sorted(rr[ds]) for ds in pd.BOARD_DATASETS_STUDY}
    return data


def main():
    pd.BOARD_DATASETS_STUDY = pd.CLASSIC_BENCHMARKS + pd.HARD_BENCHMARKS + pd.U14M_REPORTED
    data = load()
    os.makedirs(OUT, exist_ok=True)
    ref = data["MAERec-B"]
    # every model must score the same labels, in the same order
    for d, per in data.items():
        for ds, items in per.items():
            assert [(i, t) for i, _, t in items] == [(i, t) for i, _, t in ref[ds]], (d, ds)

    with open(os.path.join(OUT, "gt_composition.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["group", "dataset", "n", "space", "punct", "other", "any_non_alnum"])
        for g, dss in GROUPS.items():
            tot = Counter()
            for ds in dss:
                c = Counter()
                for _, _, t in ref[ds]:
                    ks = {kind(ch) for ch in t.lower()} - {None}
                    c["n"] += 1
                    c.update(ks)
                    c["any"] += bool(ks)
                tot.update(c)
                w.writerow([g, ds, c["n"]] + [round(100 * c[k] / c["n"], 2) for k in ("space", "punct", "other", "any")])
            w.writerow([g, "ALL (pooled)", tot["n"]] + [round(100 * tot[k] / tot["n"], 2) for k in ("space", "punct", "other", "any")])

    with open(os.path.join(OUT, "exact_u14m.csv"), "w", newline="") as fe, \
            open(os.path.join(OUT, "exact_errors.csv"), "w", newline="") as fx:
        we, wx = csv.writer(fe), csv.writer(fx)
        we.writerow(["model"] + pd.U14M_REPORTED + ["avg"])
        wx.writerow(["model", "group", "dataset", "n", "exact_errors", "fixed_by_alnum", "fixed_pct_of_exact_errors"] + TYPES)
        for d, per in data.items():
            ex = []
            for g, dss in GROUPS.items():
                tot = Counter()
                for ds in dss:
                    c = Counter()
                    for _, p, t in per[ds]:
                        p, t = p.lower(), t.lower()
                        c["n"] += 1
                        if p == t:
                            continue
                        c["err"] += 1
                        e = error_type(p, t)
                        c[e] += 1
                        c["fixed"] += e != "wrong_alnum"
                    tot.update(c)
                    if g == "u14m":
                        ex.append(100 * (c["n"] - c["err"]) / c["n"])
                    wx.writerow([d, g, ds, c["n"], c["err"], c["fixed"], round(100 * c["fixed"] / max(c["err"], 1), 2)] + [c[k] for k in TYPES])
                wx.writerow([d, g, "ALL (pooled)", tot["n"], tot["err"], tot["fixed"], round(100 * tot["fixed"] / max(tot["err"], 1), 2)] + [tot[k] for k in TYPES])
            we.writerow([d] + [round(x, 1) for x in ex] + [round(sum(ex) / len(ex), 1)])
    print("written", OUT)


if __name__ == "__main__":
    assert error_type("hello world", "hello world!") == "missing_punct"
    assert error_type("helloworld", "hello world") == "missing_space"
    assert error_type("hello-world", "hello world") == "mixed_format"
    assert error_type("hello.", "hello") == "extra_chars"
    assert error_type("hallo", "hello") == "wrong_alnum"
    main()
