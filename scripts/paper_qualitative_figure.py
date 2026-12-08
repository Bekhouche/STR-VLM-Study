"""Qualitative figure: truncated words from Union14M `incomplete`, with each
model's prediction read from the prediction files (nothing typed by hand)."""
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from paper_data import DISPLAY, FIG_DIR, PRED_DIR, alnum, crops

OUT = os.path.join(FIG_DIR, "fig_qualitative_hallucination")
DATASET = "U14M-incomplete"
INDICES = [3, 4, 9]
MODELS = ["ASTER-STR", "PARSeq-STR", "GOT-OCR-2.0-hf", "Qwen3-VL-2B-Instruct", "llava-v1.6-mistral-7b-hf",
          "InternVL3-8B-hf"]

INK, SECONDARY_INK, CORRECT, WRONG = "#0b0b0b", "#52514e", "#0ca30c", "#d03b3b"


def predictions():
    preds = {}
    for name in os.listdir(PRED_DIR):
        if not name.endswith(".jsonl") or "_part_" in name or "_bs2_" in name:
            continue
        with open(os.path.join(PRED_DIR, name)) as f:
            for line in f:
                r = json.loads(line)
                if r["dataset"] == DATASET and r["index"] in INDICES and r["model"] in MODELS:
                    preds[(r["model"], r["index"])] = (r["prediction"], r["target"])
    return preds


def main():
    ds = crops("incomplete")
    os.makedirs(FIG_DIR, exist_ok=True)
    preds = predictions()
    models = [m for m in MODELS if all((m, i) in preds for i in INDICES)]
    # Images on the first row, predictions on a second row of the same height for every
    # column, so the text lines up whatever the aspect ratio of each crop.
    fig, axes = plt.subplots(2, len(INDICES), figsize=(7.2, 1.5 + 0.2 * len(models)),
                             gridspec_kw={"height_ratios": [1.3, 0.2 * len(models)]})
    for col, idx in enumerate(INDICES):
        sample = ds[idx]
        ax, tx = axes[0, col], axes[1, col]
        ax.imshow(sample["image"].convert("RGB"))
        ax.axis("off")
        ax.set_title(f"Ground truth: \"{sample['text']}\"", fontsize=8.5, color=INK, pad=6)
        tx.axis("off")
        for row, m in enumerate(models):
            pred, target = preds[(m, idx)]
            assert target == sample["text"], (m, idx, target, sample["text"])
            color = CORRECT if alnum(pred) == alnum(target) else WRONG
            y = 1.0 - (row + 0.5) / len(models)
            tx.text(0.0, y, f"{DISPLAY[m]}:", transform=tx.transAxes, fontsize=7.5, color=SECONDARY_INK,
                    ha="left", va="center")
            tx.text(1.0, y, f"\"{pred}\"", transform=tx.transAxes, fontsize=7.5, color=color, ha="right",
                    va="center", fontweight="bold")
    fig.tight_layout(rect=[0, 0.02, 1, 1])
    fig.savefig(OUT + ".pdf", bbox_inches="tight")
    fig.savefig(OUT + ".png", bbox_inches="tight", dpi=200)
    print("qualitative figure:", [DISPLAY[m] for m in models])


if __name__ == "__main__":
    main()
