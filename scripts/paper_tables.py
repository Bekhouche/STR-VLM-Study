"""Write the LaTeX tables of the paper from the per-sample predictions.

Marks: bold = best result over all models; underline = best specialized STR
model (both STR groups). Ties at the displayed precision are all marked, and a
value can be both bold and underlined.
"""
import json
import os

from paper_data import (DISPLAY, GROUP, GROUPS, RESULTS, TABLE_DIR, TIERS, TRAINING, U14M_REPORTED, ablation_names,
                        available, load, tier_avg)

COMPLEXITY = os.path.join(RESULTS, "complexity.json")  # scripts/complexity.py
LATENCY = os.path.join(RESULTS, "latency_tysirai.json")  # scripts/run_latency.sh
STR_GROUPS = ("str_synth", "str_real")


def r1(v):
    return round(v + 1e-9, 1)


def cell(v, best_all, best_str):
    s = f"{v:.1f}"
    if best_str is not None and r1(v) == best_str:
        s = r"\underline{" + s + "}"
    if r1(v) == best_all:
        s = r"\textbf{" + s + "}"
    return s


def short(d):
    return d.replace("U14M-", "").replace("_", "-").replace("COCO-Text-V2", "COCO-Text")


def comparison_table(data, models, cols, caption, label, extra_col=None, wide=True):
    """Accuracy per dataset plus the average over `cols`; `extra_col` is shown after the
    average and excluded from it."""
    values = {m: [data["scores"][m][c]["acc"] for c in cols] for m in models}
    for m in models:
        values[m].append(sum(values[m]) / len(cols))
        if extra_col:
            values[m].append(data["scores"][m][extra_col]["acc"])
    n_cols = len(cols) + 1 + (1 if extra_col else 0)
    best_all = [max(r1(values[m][j]) for m in models) for j in range(n_cols)]
    str_models = [m for m in models if GROUP[m] in STR_GROUPS]
    best_str = [max(r1(values[m][j]) for m in str_models) for j in range(n_cols)]

    header = [short(c) for c in cols] + ["Avg."] + ([short(extra_col) + r"$^\dagger$"] if extra_col else [])
    lines = [r"\begin{table*}[t]" if wide else r"\begin{table}[t]", r"\caption{%s}" % caption,
             r"\label{%s}" % label, r"\centering"]
    if wide:
        lines.append(r"\resizebox{\textwidth}{!}{%")
    lines += [r"\begin{tabular}{l" + "c" * len(cols) + "c" + ("c" if extra_col else "") + "}", r"\hline",
              "Model & " + " & ".join(header) + r" \\", r"\hline"]
    for g, title in GROUPS.items():
        group_models = [m for m in models if GROUP[m] == g]
        if not group_models:
            continue
        lines.append(r"\multicolumn{%d}{l}{\textit{%s}} \\" % (n_cols + 1, title))
        for m in group_models:
            cells = [cell(v, best_all[j], best_str[j] if GROUP[m] in STR_GROUPS else None)
                     for j, v in enumerate(values[m])]
            lines.append(f"{DISPLAY[m]} & " + " & ".join(cells) + r" \\")
        lines.append(r"\hline")
    lines.append(r"\end{tabular}")
    if wide:
        lines.append(r"}")
    lines.append(r"\end{table*}" if wide else r"\end{table}")
    return "\n".join(lines) + "\n"


def summary_table(data, models):
    """Tier averages for the three metrics."""
    metrics = [("acc", "Acc."), ("exact", "Exact"), ("ned", "1-NED")]
    tiers = [("classic", "Classic"), ("harder", "Harder"), ("u14m", "Union14M")]
    values = {m: [tier_avg(data, m, t, k) for t, _ in tiers for k, _ in metrics] for m in models}
    n = len(tiers) * len(metrics)
    best_all = [max(r1(values[m][j]) for m in models) for j in range(n)]
    str_models = [m for m in models if GROUP[m] in STR_GROUPS]
    best_str = [max(r1(values[m][j]) for m in str_models) for j in range(n)]
    lines = [r"\begin{table*}[t]",
             r"\caption{Average results per benchmark group: alphanumeric word accuracy (Acc., main metric), "
             r"case-insensitive exact match on the raw strings (Exact), and $1-\mathrm{NED}$ (normalized edit "
             r"distance on the alphanumeric strings). Union14M averages the 7 benchmark categories. "
             r"Bold: best overall; underlined: best specialized STR model.}",
             r"\label{tab:summary}", r"\centering", r"\resizebox{\textwidth}{!}{%",
             r"\begin{tabular}{lccccccccc}", r"\hline",
             " & " + " & ".join(r"\multicolumn{3}{c}{%s}" % t
                                for _, t in tiers) + r" \\ \cmidrule(lr){2-4}\cmidrule(lr){5-7}\cmidrule(lr){8-10}",
             "Model & " + " & ".join(k for _ in tiers for _, k in metrics) + r" \\", r"\hline"]
    for g, title in GROUPS.items():
        group_models = [m for m in models if GROUP[m] == g]
        if not group_models:
            continue
        lines.append(r"\multicolumn{%d}{l}{\textit{%s}} \\" % (n + 1, title))
        for m in group_models:
            cells = [cell(v, best_all[j], best_str[j] if GROUP[m] in STR_GROUPS else None)
                     for j, v in enumerate(values[m])]
            lines.append(f"{DISPLAY[m]} & " + " & ".join(cells) + r" \\")
        lines.append(r"\hline")
    lines += [r"\end{tabular}", r"}", r"\end{table*}"]
    return "\n".join(lines) + "\n"


def incomplete_table(data, models):
    lines = [r"\begin{table}[tp]",  # with 19 STR rows, [t] alone defers it to the end of the text
             r"\caption{Truncated words. Word accuracy on Union14M \texttt{incomplete} (ground truth = the "
             r"visible, truncated text) and on \texttt{incomplete-ori}, which holds the same words before "
             r"truncation in separate crops. Completions: share of wrong \texttt{incomplete} predictions that "
             r"contain the whole visible text and are longer. Restored: share of wrong predictions on the %d "
             r"paired crops that are exactly the original full word.}" % data["n_paired"],
             r"\label{tab:incomplete}", r"\centering", r"\resizebox{\columnwidth}{!}{%", r"\begin{tabular}{lcccc}",
             r"\hline",
             r"Model & incomplete & incomplete-ori & Completions (\%) & Restored (\%) \\", r"\hline"]
    fmt = lambda v: "--" if v is None else f"{v:.0f}"
    for g, title in GROUPS.items():
        group_models = [m for m in models if GROUP[m] == g]
        if not group_models:
            continue
        lines.append(r"\multicolumn{5}{l}{\textit{%s}} \\" % title)
        for m in group_models:
            s = data["scores"][m]
            lines.append(f"{DISPLAY[m]} & {s['U14M-incomplete']['acc']:.1f} & {s['U14M-incomplete_ori']['acc']:.1f}"
                         f" & {fmt(data['completion'].get(m))} & {fmt(data['restoration'].get(m))} \\\\")
        lines.append(r"\hline")
    lines += [r"\end{tabular}", r"}", r"\end{table}"]
    return "\n".join(lines) + "\n"


def prompt_table(data, models):
    """Prompt ablation of the general VLMs; None while the runs are missing."""
    sc = data["scores"]
    rows = []
    for m in [m for m in models if GROUP[m] == "vlm"]:
        a = ablation_names(m)
        need = [(a["visible"], "U14M-incomplete"), (a["visible"], "U14M-incomplete_ori"),
                (a["multiword"], "U14M-multi_words"), (a["multiword"], "SVT")]
        if not all(d in sc.get(n, {}) for n, d in need):
            return None
        v = [sc[m]["U14M-incomplete"]["acc"], sc[a["visible"]]["U14M-incomplete"]["acc"],
             sc[m]["U14M-incomplete_ori"]["acc"], sc[a["visible"]]["U14M-incomplete_ori"]["acc"],
             data["completion"][m], data["completion"][a["visible"]],
             sc[m]["U14M-multi_words"]["acc"], sc[a["multiword"]]["U14M-multi_words"]["acc"],
             sc[m]["SVT"]["acc"], sc[a["multiword"]]["SVT"]["acc"]]
        rows.append(f"{DISPLAY[m]} & " + " & ".join(f"{x:.1f}" for x in v) + r" \\")
    return "\n".join([
        r"\begin{table*}[t]",
        r"\caption{Prompt ablation for the general VLMs: word accuracy (\%) with the default and the alternative "
        r"(alt.) instruction, one pair of columns per dataset. Left: \emph{Visible} instruction (``Transcribe "
        r"exactly the characters visible in this image, even if the word is cut off. Reply with only those "
        r"characters.''), aimed at \texttt{incomplete}; \texttt{incomplete-ori} holds the same words before "
        r"truncation, so a drop there is a cost of the instruction. Completions: as in Table~\ref{tab:incomplete}. "
        r"Right: \emph{Multi-word} instruction (``What text is written in this image? It may contain more than one "
        r"word. Reply with only the text, nothing else.''), aimed at multi-words; SVT holds single words, so a "
        r"drop there is again a cost.}",
        r"\label{tab:prompt}", r"\centering", r"\resizebox{\textwidth}{!}{", r"\begin{tabular}{l*{10}{c}}",
        r"\hline",
        r" & \multicolumn{6}{c}{\emph{Visible} instruction} & \multicolumn{4}{c}{\emph{Multi-word} instruction} \\",
        r" & \multicolumn{2}{c}{incomplete} & \multicolumn{2}{c}{incomplete-ori} & \multicolumn{2}{c}{Completions (\%)}"
        r" & \multicolumn{2}{c}{multi-words} & \multicolumn{2}{c}{SVT} \\",
        r"Model" + " & default & alt." * 5 + r" \\", r"\hline", *rows, r"\hline",
        r"\end{tabular}", r"}", r"\end{table*}"]) + "\n"


def keepratio_table(data, models):
    """STR models with aspect-ratio-preserving input; None while the run is missing."""
    sc = data["scores"]
    rows = []
    for m in [m for m in models if GROUP[m] in STR_GROUPS]:
        k = ablation_names(m)["keepratio"]
        if not all(d in sc.get(k, {}) for t in TIERS.values() for d in t):
            return None
        cells = []
        for t in ("classic", "harder", "u14m"):
            new = sum(sc[k][d]["acc"] for d in TIERS[t]) / len(TIERS[t])
            cells.append(f"{tier_avg(data, m, t):.1f} & {new:.1f}")
        cells.append(f"{sc[m]['U14M-multi_words']['acc']:.1f} & {sc[k]['U14M-multi_words']['acc']:.1f}")
        rows.append(f"{DISPLAY[m]} & " + " & ".join(cells) + r" \\")
    return "\n".join([
        r"\begin{table}[t]",
        r"\caption{Specialized STR models with the crop stretched to the model's input size (default, as in "
        r"training) and with its aspect ratio kept and the image padded on the right (kept). Word accuracy "
        r"(\%); Union14M is the average over its 7 categories.}",
        r"\label{tab:keepratio}", r"\centering", r"\resizebox{\columnwidth}{!}{%", r"\begin{tabular}{l*{8}{c}}",
        r"\hline",
        r" & \multicolumn{2}{c}{Classic} & \multicolumn{2}{c}{Harder} & \multicolumn{2}{c}{Union14M}"
        r" & \multicolumn{2}{c}{multi-words} \\",
        r"Model" + " & default & kept" * 4 + r" \\", r"\hline", *rows, r"\hline",
        r"\end{tabular}", r"}", r"\end{table}"]) + "\n"


def complexity_table(models):
    if not os.path.exists(COMPLEXITY):
        return None
    size = json.load(open(COMPLEXITY))
    # latency and peak memory of `tysirai benchmark-latency` (one entry per TysirAI model name)
    lat = {}
    if os.path.exists(LATENCY):
        from collect_board import NAMES
        lat = {NAMES[k.split("/", 1)[1]]: v for k, v in json.load(open(LATENCY)).items() if k.split("/", 1)[1] in NAMES}

    def cost(m):
        return f"{lat[m]['ms_per_crop_median']:.1f} & {lat[m]['peak_memory_gb']:.2f}" if m in lat else "-- & --"
    lines = [r"\begin{table}[t]",
             r"\caption{Model size, compute and training data. Parameters are counted on the loaded models. "
             r"GFLOPs are counted by TysirAI~\cite{bekhouche_tysirai} (PyTorch FLOP counter, attention kernels included) on one forward "
             r"pass of the first IIIT5K crop, resized to $32\times128$ and then to the model's input size, for the "
             r"STR models; autoregressive decoders stop at the end token, so their count grows with the word "
             r"length. GFLOPs are not reported for the VLMs, whose "
             r"cost depends on the number of visual tokens and generated tokens. Latency: median time per crop over "
             r"200 IIIT5K crops, one crop at a time after 10 warm-up crops, on one NVIDIA L4 GPU, preprocessing and "
             r"decoding included; memory: peak GPU memory allocated, weights included.}",
             r"\label{tab:complexity}", r"\centering", r"\resizebox{\columnwidth}{!}{%", r"\begin{tabular}{lccccc}",
             r"\hline", r"Model & Params (M) & GFLOPs & Latency (ms) & Memory (GB) & Training data \\", r"\hline"]
    for g in GROUPS:
        for m in [m for m in models if GROUP[m] == g]:
            if g in STR_GROUPS:
                p, gf = size[m]["parameters"] / 1e6, size[m]["gflops"]
                lines.append(f"{DISPLAY[m]} & {p:.1f} & {'--' if gf is None else f'{gf:.2f}'} & {cost(m)} & "
                             f"{TRAINING[m]} \\\\")
            else:
                params = f"{size[m]['parameters'] / 1e6:,.0f}".replace(",", "{,}")
                lines.append(f"{DISPLAY[m]} & {params} & -- & {cost(m)} & -- \\\\")
        lines.append(r"\hline")
    lines += [r"\end{tabular}", r"}", r"\end{table}"]
    return "\n".join(lines) + "\n"


def main():
    data = load()
    models = available(data)
    missing = [m for m in DISPLAY if m not in models]
    if missing:
        print("WARNING: no complete predictions for", missing)
    os.makedirs(TABLE_DIR, exist_ok=True)
    tables = {
        "tab_classic.tex": comparison_table(
            data, models, TIERS["classic"],
            r"Word accuracy (\%, alphanumeric, case-insensitive) on the classic 7-benchmark suite. "
            r"Bold: best overall; underlined: best specialized STR model.", "tab:classic"),
        "tab_harder.tex": comparison_table(
            data, models, TIERS["harder"],
            r"Word accuracy (\%) on harder real-world sets. Bold: best overall; underlined: best specialized "
            r"STR model.", "tab:harder", wide=False),
        "tab_u14m.tex": comparison_table(
            data, models, U14M_REPORTED,
            r"Word accuracy (\%) on the 7 Union14M-Benchmark categories~\cite{jiang2023union14m}. "
            r"$^\dagger$\texttt{incomplete-ori} is an extra split of the dataset repository (the "
            r"\texttt{incomplete} words before truncation, in separate crops); it is not a benchmark category "
            r"and is not included in the average. Bold: best overall; underlined: best specialized STR model.",
            "tab:u14m", extra_col="U14M-incomplete_ori"),
        "tab_summary.tex": summary_table(data, models),
        "tab_incomplete.tex": incomplete_table(data, models),
        "tab_complexity.tex": complexity_table(models),
        "tab_prompt.tex": prompt_table(data, models),
        "tab_keepratio.tex": keepratio_table(data, models),
    }
    for name in [n for n, t in tables.items() if t is None]:
        print(f"{name}: its runs are not complete (ablations, complexity.py), not written")
        del tables[name]
    for name, text in tables.items():
        with open(os.path.join(TABLE_DIR, name), "w") as f:
            f.write(text)
    print("tables written:", ", ".join(tables))


if __name__ == "__main__":
    main()
