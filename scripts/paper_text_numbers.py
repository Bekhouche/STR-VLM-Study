"""Numbers quoted in the text of the paper that are not read from a table, computed from the prediction set
predictions/ (see paper_data).

    python scripts/paper_text_numbers.py          # -> results/text_numbers.json
"""
import json
import re
import sys

import paper_data as pd

GENERAL = ["Qwen3-VL-2B-Instruct", "Qwen3-VL-8B-Instruct", "Qwen2.5-VL-7B-Instruct", "llava-v1.6-mistral-7b-hf",
           "InternVL3-8B-hf"]
BIG = "Qwen3-VL-32B-Instruct-FP8"
GOT = "GOT-OCR-2.0-hf"
SYNTH = [m for m, _, g, _ in pd.MODELS if g == "str_synth"]
RECENT = ["ABINet-STR", "MGP-STR", "CLIP4STR-B-STR", "PARSeq-STR", "MAERec-B-STR"]
OLDER_SCRATCH = [m for m in SYNTH if m not in ("CLIP4STR-B-STR",)]  # trained from scratch on synthetic data
NUMBER_WORDS = re.compile(r"\b(zero|one|two|three|four|five|six|seven|eight|nine|ten|eleven|twelve|thirteen|fourteen|"
                          r"fifteen|sixteen|seventeen|eighteen|nineteen|twenty|thirty|forty|fifty|sixty|seventy|"
                          r"eighty|ninety|hundred|thousand)\b", re.I)

rows = pd.load_rows()
S = pd.compute(rows)
pairs = pd.full_words(rows)
A = pd.alnum
r1 = lambda x: None if x is None else round(x, 1)


def acc(m, d, key="acc"):
    return S[m][d][key] if m in S and d in S[m] else None


def tier(m, t, key="acc"):
    sets = pd.TIERS[t]
    if not all(acc(m, d) is not None for d in sets):
        return None
    return sum(acc(m, d, key) for d in sets) / len(sets)


def items(m, d):
    return sorted(rows.get((m, d), []))


def wrong(m, d):
    return [(p, t) for _, p, t in items(m, d) if A(p) != A(t)]


def restored_share(m):
    it = items(m, "U14M-incomplete")
    if not it:
        return None
    return 100 * sum(i in pairs and A(p) != A(t) and A(p) in pairs[i] for i, p, t in it) / len(it)


out = {"models": {}}
for m in [x for x, _, _, _ in pd.MODELS] + [BIG]:
    if m not in S:
        continue
    e = out["models"][m] = {}
    for t in ("classic", "harder", "u14m"):
        e[t] = r1(tier(m, t))
        e[t + "_exact"] = r1(tier(m, t, "exact"))
        e[t + "_ned"] = r1(tier(m, t, "ned"))
    e["per_dataset"] = {d: r1(v["acc"]) for d, v in S[m].items()}
    e["harder_wo_svhn"] = r1((acc(m, "COCO-Text-V2") + acc(m, "TextZoom")) / 2) if acc(m, "SVHN") is not None else None
    if acc(m, "U14M-incomplete") is not None:
        e["incomplete_error"] = r1(100 - acc(m, "U14M-incomplete"))
        e["completion_rate"] = r1(pd.completion_rate(rows, m))
        e["restoration_rate"] = r1(pd.restoration_rate(rows, m, pairs))
        e["restored_share_of_crops"] = r1(restored_share(m))
    for kind in ("visible", "multiword", "keepratio"):
        n = pd.ablation_names(m)[kind]
        if n in S:
            e[kind] = {d: r1(v["acc"]) for d, v in S[n].items()}
            if kind == "visible" and acc(n, "U14M-incomplete") is not None:
                e["visible_restoration_rate"] = r1(pd.restoration_rate(rows, n, pairs))
    if m in GENERAL + [BIG, GOT, "Florence-2-large"]:
        allp = [p for (mm, d), it in rows.items() if mm == m for _, p, _ in it]
        sv = [p for _, p, _ in items(m, "SVHN")]
        e["space_share"] = r1(100 * sum(" " in p.strip() for p in allp) / len(allp))
        e["space_on_svhn"] = r1(100 * sum(" " in p.strip() for p in sv) / max(1, sum(" " in p.strip() for p in allp)))
        e["empty_share"] = r1(100 * sum(not p.strip() for p in allp) / len(allp))
        e["empty_on_svhn"] = r1(100 * sum(not p.strip() for p in sv) / max(1, sum(not p.strip() for p in allp)))
        w = wrong(m, "SVHN")
        e["svhn_spelled_out"] = r1(100 * sum(bool(NUMBER_WORDS.search(p)) for p, _ in w) / len(w))
        e["svhn_empty_of_errors"] = r1(100 * sum(not A(p) for p, _ in w) / len(w))
        w = wrong(m, "U14M-multi_words")
        e["mw_first_word"] = r1(100 * sum(A(p) == A(t.split()[0]) for p, t in w if t.split()) / len(w))
        it = items(m, "U14M-salient")
        e["salient_target_plus_context"] = r1(100 * sum(A(t) in A(p) and len(A(p)) > len(A(t)) for _, p, t in it)
                                              / len(it))
out["n_paired"] = len(pairs)
json.dump(out, open(f"{pd.RESULTS}/text_numbers.json", "w"), indent=1)
json.dump(out, sys.stdout, indent=1)
