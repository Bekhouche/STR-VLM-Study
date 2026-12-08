"""Table 6: the checkpoints run with their authors' code (predictions_realpairs/, written by the eval_*.py scripts of
this folder) next to the synthetic-data checkpoints of the main tables (predictions/, from the TysirAI board), with
the paper's metric. Output: results/realpairs_metrics.json and outputs/tables/tab_realpairs.tex.

    python realpairs/score_realpairs.py
"""
import collections
import glob
import json
import os

from common import OUT_DIR, pd

rows = collections.defaultdict(list)
for f in sorted(glob.glob(os.path.join(OUT_DIR, "*.jsonl"))):
    if f.endswith("_test.jsonl"):
        continue
    for line in open(f):
        r = json.loads(line)
        rows[(r["model"], r["dataset"])].append((r["index"], r["prediction"], r["target"]))
# the synthetic-data ports and PARSeq: the paper's prediction set (pd.PRED_DIR)
for k, v in pd.load_rows().items():
    if k[0] in ("CRNN-STR", "TPS-ResNet-BiLSTM-Attn-STR", "ABINet-STR", "PARSeq-STR"):
        rows[k] = v
S = pd.compute(rows)


def avg(m, t):
    return sum(S[m][d]["acc"] for d in pd.TIERS[t]) / len(pd.TIERS[t])


names = ["CRNN-STR", "CRNN-real", "TPS-ResNet-BiLSTM-Attn-STR", "TRBA-real", "ABINet-STR", "ABINet-real",
         "ViTSTR-real", "PARSeq-STR", "PARSeq-strhub", "SVTRv2-B-real", "IGTR-syn", "IGTR-u14m", "SMTR-syn", "SMTR-u14m"]
cats = pd.TIERS["u14m"]
print("model".ljust(28), "classic harder u14m |", " ".join(c[5:] for c in cats), "| inc_ori SVHN")
out = {}
for m in names:
    vals = [avg(m, t) for t in ("classic", "harder", "u14m")]
    per = [S[m][c]["acc"] for c in cats]
    print(m.ljust(28), " ".join(f"{v:6.1f}" for v in vals), "|", " ".join(f"{v:5.1f}" for v in per),
          f"| {S[m]['U14M-incomplete_ori']['acc']:5.1f} {S[m]['SVHN']['acc']:5.1f}")
    out[m] = {"classic": vals[0], "harder": vals[1], "u14m": vals[2],
              **{c: S[m][c]["acc"] for c in cats + ["U14M-incomplete_ori"] + pd.TIERS["classic"] + pd.TIERS["harder"]}}
json.dump(out, open(f"{pd.RESULTS}/realpairs_metrics.json", "w"), indent=1)


# LaTeX table: same architecture, synthetic vs real training data
PAIRS = [("CRNN", "CRNN-STR", "MJ", "CRNN-real", "Real"),
         ("TRBA", "TPS-ResNet-BiLSTM-Attn-STR", "MJ+ST", "TRBA-real", "Real"),
         ("ABINet", "ABINet-STR", "MJ+ST", "ABINet-real", "Real"),
         ("IGTR-PD", "IGTR-syn", "MJ+ST", "IGTR-u14m", "Union14M-L"),
         ("SMTR", "SMTR-syn", "MJ+ST", "SMTR-u14m", "Union14M-L"),
         ("PARSeq", None, None, "PARSeq-STR", "Real"),  # ViTSTR-real stays in the metrics, not in the table
         ("SVTRv2-B", None, None, "SVTRv2-B-real", "Union14M-L-Filter")]
cols = ["classic", "harder", "u14m", "U14M-curve", "U14M-multi_oriented", "U14M-artistic"]
lines = [r"\begin{table}[t]",
         r"\caption{Same architecture, synthetic or real training data. Word accuracy (\%) of the synthetic-data "
         r"checkpoints of the main tables, run with TysirAI~\cite{bekhouche_tysirai}, and of the real-data checkpoints "
         r"released with PARSeq~\cite{bautista2022parseq}, run with their authors' code. IGTR-PD~\cite{du2025igtr}, SMTR~\cite{du2025smtr} and SVTRv2-B~\cite{du2025svtrv2}: checkpoints released by their authors, run with their code. Real: the real labeled training set of PARSeq. Union14M-L-Filter: Union14M-L without the images that overlap the evaluation benchmarks. "
         r"Union14M: average over its 7 categories.}",
         r"\label{tab:realpairs}", r"\centering", r"\resizebox{\columnwidth}{!}{%", r"\begin{tabular}{llcccccc}", r"\hline",
         r"Model & Training data & Classic & Harder & Union14M & curve & multi-oriented & artistic \\", r"\hline"]
for disp, syn, data, real, rdata in PAIRS:
    if syn:
        lines.append(f"{disp} & {data} & " + " & ".join(f"{out[syn][c]:.1f}" for c in cols) + r" \\")
    lines.append(f"{disp} & {rdata} & " + " & ".join(f"{out[real][c]:.1f}" for c in cols) + r" \\")
    lines.append(r"\hline")
lines += [r"\end{tabular}", r"}", r"\end{table}"]
os.makedirs(pd.TABLE_DIR, exist_ok=True)
open(os.path.join(pd.TABLE_DIR, "tab_realpairs.tex"), "w").write("\n".join(lines) + "\n")
print("table written")
