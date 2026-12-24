"""Exact match of the 7 VLMs with and without the answer post-processing (scripts/run_raw.sh runs).

Imports each complete runs/<ref>__raw run to predictions/tysirai_<study model>__raw.jsonl, then compares
with the stored board predictions (parser mode "trim"). Options, applied to the raw answer
(already stripped of surrounding white space by parser mode "strip"):
  trim    strip " ' . , ! ? at both ends (the board setting; must reproduce the stored predictions)
  raw     nothing more
  quotes  strip only " and ' at both ends
Writes results/exact_analysis/vlm_raw_exact.csv: per model, group and option the unweighted mean over the
group's datasets (as in the summary table) of Exact, word accuracy and 1-NED, plus how many raw answers
trim changes and how many trimmed answers differ from the stored ones; vlm_raw_exact_per_dataset.csv gives the
same per dataset.
"""
import csv
import glob
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import paper_data as pd  # noqa: E402
from collect_board import NAMES, import_folder  # noqa: E402

TRIM = "\"'.,!?"
OPTIONS = {"trim": lambda s: s.strip().strip(TRIM), "raw": lambda s: s.strip(), "quotes": lambda s: s.strip().strip("\"'")}
REFS = ["Florence-2-large-STR@v1", "GOT-OCR-2.0-STR@v1", "Qwen3-VL-2B-STR@v1", "Qwen3-VL-8B-STR@v2",
        "Qwen2.5-VL-7B-STR@v2", "LLaVA-NeXT-Mistral-7B-STR@v2", "InternVL3-8B-STR@v2"]
OUT = os.path.join(pd.RESULTS, "exact_analysis", "vlm_raw_exact.csv")
OUT_DS = OUT.replace(".csv", "_per_dataset.csv")


def main():
    for ref in REFS:
        runs = [os.path.dirname(p) for p in glob.glob(os.path.join(pd.ROOT, "runs", ref + "__raw", "*", "run.json"))
                if json.load(open(p)).get("status") == "complete"]
        if runs:
            assert len(runs) == 1, ref
            import_folder(os.path.join(runs[0], "predictions"), NAMES[ref] + "__raw")
    rows = pd.load_rows()
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    with open(OUT, "w", newline="") as f, open(OUT_DS, "w", newline="") as fd:
        w, wd = csv.writer(f), csv.writer(fd)
        w.writerow(["model", "group", "option", "exact", "acc", "ned", "n", "changed_by_option", "trim_vs_stored_diff"])
        wd.writerow(["model", "group", "dataset", "option", "exact", "acc", "ned", "n", "changed_by_option",
                     "trim_vs_stored_diff"])
        for ref in REFS:
            m = NAMES[ref]
            if (m + "__raw", "IIIT5K") not in rows:
                print("not done:", ref)
                continue
            for g, dss in pd.TIERS.items():
                for opt, fn in OPTIONS.items():
                    ex, ac, nd, n, changed, diff = [], [], [], 0, 0, 0
                    for ds in dss:
                        stored = dict((i, p) for i, p, _ in rows[(m, ds)])
                        raw = sorted(rows[(m + "__raw", ds)])
                        assert len(raw) == len(stored), (m, ds)
                        e = a = d = ch = df = 0
                        for i, r, t in raw:
                            p = fn(r)
                            ch += p != r
                            df += OPTIONS["trim"](r) != stored[i]
                            e += p.lower() == t.lower()
                            a += pd.alnum(p) == pd.alnum(t)
                            d += pd.ned(pd.alnum(p), pd.alnum(t))
                        k = len(raw)
                        n += k
                        changed += ch
                        diff += df
                        wd.writerow([pd.DISPLAY[m], g, ds, opt, round(100 * e / k, 2), round(100 * a / k, 2),
                                     round(100 * d / k, 2), k, ch, df])
                        ex.append(100 * e / k); ac.append(100 * a / k); nd.append(100 * d / k)
                    avg = lambda v: round(sum(v) / len(v), 2)  # noqa: E731
                    w.writerow([pd.DISPLAY[m], g, opt, avg(ex), avg(ac), avg(nd), n, changed, diff])
    print("written", OUT, OUT_DS)


if __name__ == "__main__":
    assert OPTIONS["trim"](' "Hello!" ') == "Hello" and OPTIONS["quotes"]('"Hello!"') == "Hello!"
    assert OPTIONS["raw"](" it's. ") == "it's."
    main()
