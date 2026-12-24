"""Table 8 (truncated words) and Figures A.1 and A.2 with the 3 real-data checkpoints of the updated summary table
(IGTR-PD, SMTR and SVTRv2-B, authors' code, predictions_realpairs/), added to the real-data group. PARSeq and MAERec-B are left out: their training data
overlaps the Union14M benchmark.

Same code as paper_tables.incomplete_table and paper_figures.main; only the model list grows. Writes
outputs/tables_v2/tab_incomplete.tex and outputs/figures_v2/{fig_tier_comparison,fig_u14m_per_category}.{pdf,png}.

    python scripts/paper_v2_extras.py
"""
import os

import paper_data as pd
import paper_figures as pf
import paper_tables as pt

REAL = {"IGTR-u14m": "IGTR-PD", "SMTR-u14m": "SMTR", "SVTRv2-B-real": "SVTRv2-B"}
REAL_SHADES = ["#9ec5f4", "#4a6fa5"]  # the best real-data model keeps the real-data blue of the paper
DROP = {"PARSeq-STR", "MAERec-B-STR"}  # trained on data that overlaps the Union14M benchmark (186 crops)


def main():
    data = pd.load()
    rows = pd.load_rows()  # board predictions, for the pairs of incomplete / incomplete_ori
    pairs = pd.full_words(rows)
    assert len(pairs) == data["n_paired"]
    real = {}
    for m in REAL:
        real.update(_rows(os.path.join(pd.ROOT, "predictions_realpairs", m + ".jsonl")))
    data["scores"].update(pd.compute(real))
    for m, d in REAL.items():
        assert set(pd.BOARD_DATASETS_STUDY) <= set(data["scores"][m]), m
        data["completion"][m] = pd.completion_rate(real, m)
        data["restoration"][m] = pd.restoration_rate(real, m, pairs)
        pd.DISPLAY[m], pd.GROUP[m] = d, "str_real"  # the dicts paper_tables and paper_figures imported

    models = [m for m in pd.available(data) if m not in DROP]
    i = max(j for j, m in enumerate(models) if pd.GROUP[m] == "str_synth") + 1
    models[i:i] = list(REAL)

    out = os.path.join(pd.ROOT, "outputs", "tables_v2")
    os.makedirs(out, exist_ok=True)
    open(os.path.join(out, "tab_incomplete.tex"), "w").write(pt.incomplete_table(data, models))

    pf.available = lambda d: [m for m in pd.available(d) if m not in DROP] + list(REAL)
    chosen, colors = pf.selected_models(data)
    best = chosen[1][0]
    assert best in REAL and not DROP & {m for m, _ in chosen}, chosen
    chosen[2:2] = [(m, f"{d} (real-data STR)") for m, d in REAL.items() if m != best]
    colors[2:2] = REAL_SHADES
    pf.OUT_DIR = os.path.join(pd.ROOT, "outputs", "figures_v2")
    os.makedirs(pf.OUT_DIR, exist_ok=True)
    pf.load = lambda: data
    pf.selected_models = lambda _: (chosen, colors)
    pf.main()
    print("->", out, pf.OUT_DIR)


def _rows(path):
    import json
    from collections import defaultdict
    rows = defaultdict(list)
    for line in open(path):
        r = json.loads(line)
        rows[(r["model"], r["dataset"])].append((r["index"], r["prediction"], r["target"]))
    return rows


pd.BOARD_DATASETS_STUDY = [pd.study_name(d) for d in pd.BOARD_DATASETS]

if __name__ == "__main__":
    main()
