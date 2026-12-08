"""Figures of the paper, from the per-sample predictions (see paper_data.py)."""
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from paper_data import DISPLAY, FIG_DIR, GROUP, TIERS, U14M_REPORTED, available, load, tier_avg

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
OUT_DIR = FIG_DIR

INK, SECONDARY_INK, GRID, AXIS = "#0b0b0b", "#52514e", "#e1e0d9", "#c3c2b7"
# One hue per family; shades within a family.
COLORS = {
    "str_synth": "#2a78d6",
    "str_real": "#6aa7ee",
    "ocr_vlm": ["#8d5bd1", "#b994e8"],
    "vlm": ["#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300"],
}

plt.rcParams.update({
    "font.family": "sans-serif", "font.size": 9, "text.color": INK, "axes.edgecolor": AXIS,
    "axes.labelcolor": INK, "xtick.color": SECONDARY_INK, "ytick.color": SECONDARY_INK, "axes.grid": True,
    "grid.color": GRID, "grid.linewidth": 0.8, "axes.axisbelow": True, "svg.fonttype": "none",
})


def selected_models(data):
    """Best synthetic-data STR model and best real-data STR model (mean of the three tier
    averages), then every OCR VLM and general VLM."""
    models = available(data)
    overall = lambda m: np.mean([tier_avg(data, m, t) for t in TIERS])
    chosen, colors = [], []
    for g in ("str_synth", "str_real"):
        group = [m for m in models if GROUP[m] == g]
        if group:
            best = max(group, key=overall)
            chosen.append((best, f"{DISPLAY[best]} (best {'synthetic' if g == 'str_synth' else 'real-data'} STR)"))
            colors.append(COLORS[g])
    for g in ("ocr_vlm", "vlm"):
        for i, m in enumerate([m for m in models if GROUP[m] == g]):
            chosen.append((m, DISPLAY[m]))
            colors.append(COLORS[g][i % len(COLORS[g])])
    return chosen, colors


def grouped_bars(ax, chosen, colors, groups, values, labels_on_bars):
    n = len(chosen)
    width = 0.84 / n
    x = np.arange(len(groups))
    for i, ((m, label), c) in enumerate(zip(chosen, colors)):
        offset = (i - (n - 1) / 2) * width
        bars = ax.bar(x + offset, values[m], width=width * 0.92, label=label, color=c, edgecolor="white",
                      linewidth=0.5)
        if labels_on_bars:
            for b, v in zip(bars, values[m]):
                ax.text(b.get_x() + b.get_width() / 2, v + 1.0, f"{v:.0f}", ha="center", va="bottom",
                        fontsize=5.5, color=SECONDARY_INK)
    ax.set_xticks(x)
    ax.set_ylabel("Word accuracy (%)")
    ax.set_ylim(0, 105)
    ax.spines[["top", "right"]].set_visible(False)


def save(fig, name):
    fig.tight_layout()
    fig.savefig(os.path.join(OUT_DIR, f"{name}.pdf"), bbox_inches="tight")
    fig.savefig(os.path.join(OUT_DIR, f"{name}.png"), bbox_inches="tight", dpi=200)
    plt.close(fig)


def main():
    data = load()
    chosen, colors = selected_models(data)
    os.makedirs(OUT_DIR, exist_ok=True)

    tiers = [("classic", "Classic 7-benchmark\nsuite"), ("harder", "Harder real-world\nsets"),
             ("u14m", "Union14M-Benchmark\n(7 categories)")]
    fig, ax = plt.subplots(figsize=(7.2, 4.2))
    values = {m: [tier_avg(data, m, t) for t, _ in tiers] for m, _ in chosen}
    grouped_bars(ax, chosen, colors, tiers, values, labels_on_bars=True)
    ax.set_xticklabels([label for _, label in tiers])
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.17), ncol=3, frameon=False, fontsize=7)
    save(fig, "fig_tier_comparison")

    fig, ax = plt.subplots(figsize=(7.2, 4.4))
    values = {m: [data["scores"][m][d]["acc"] for d in U14M_REPORTED] for m, _ in chosen}
    grouped_bars(ax, chosen, colors, U14M_REPORTED, values, labels_on_bars=False)
    ax.set_xticklabels([d.replace("U14M-", "").replace("_", "\n") for d in U14M_REPORTED], fontsize=8)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.2), ncol=3, frameon=False, fontsize=7)
    save(fig, "fig_u14m_per_category")
    print("figures written:", [m for m, _ in chosen])


if __name__ == "__main__":
    main()
