"""Sample for the manual restoration audit (review item B12): 100 truncated crops of the Union14M incomplete
category that a general VLM restored to the full word (20 per general VLM, seed 0). For each, the annotator
decides whether the restored character is partly visible in the crop (then the restoration is a reading, not a
guess). Writes results/restoration_audit/restoration_audit.csv (empty 'visible' column to fill: yes / partly / no) and
contact sheets restoration_audit_<k>.png with the crop, its visible label and the VLM answer.
"""
import csv
import os
import random

from PIL import Image, ImageDraw

import paper_data as pd

VLMS = ["Qwen3-VL-2B-Instruct", "Qwen3-VL-8B-Instruct", "Qwen2.5-VL-7B-Instruct", "llava-v1.6-mistral-7b-hf",
        "InternVL3-8B-hf"]
PER_MODEL, PER_SHEET, COLS, TILE_W, TILE_H = 20, 20, 4, 420, 160
OUT = os.path.join(pd.RESULTS, "restoration_audit")

rows = pd.load_rows()
pairs = pd.full_words(rows)
ds = pd.crops("incomplete")
rng = random.Random(0)
sample = []
for m in VLMS:
    restored = [(i, p, t) for i, p, t in rows[(m, "U14M-incomplete")]
                if i in pairs and pd.alnum(p) != pd.alnum(t) and pd.alnum(p) in pairs[i]]
    sample += [(m, i, p, t) for i, p, t in rng.sample(sorted(restored), PER_MODEL)]
assert len(sample) == PER_MODEL * len(VLMS)

os.makedirs(OUT, exist_ok=True)
with open(f"{OUT}/restoration_audit.csv", "w", newline="") as f:
    w = csv.writer(f)
    w.writerow(["id", "model", "index", "visible_label", "vlm_answer", "visible"])
    for k, (m, i, p, t) in enumerate(sample):
        w.writerow([k, m, i, t, p, ""])

for s in range(0, len(sample), PER_SHEET):
    sheet = Image.new("RGB", (TILE_W * COLS, TILE_H * (PER_SHEET // COLS)), "white")
    draw = ImageDraw.Draw(sheet)
    for k, (m, i, p, t) in enumerate(sample[s:s + PER_SHEET]):
        img = ds[i]["image"].convert("RGB")
        r = min((TILE_W - 10) / img.width, (TILE_H - 30) / img.height)  # upscale small crops to judge edge characters
        img = img.resize((max(1, round(img.width * r)), max(1, round(img.height * r))), Image.BICUBIC)
        x, y = (k % COLS) * TILE_W, (k // COLS) * TILE_H
        sheet.paste(img, (x + 5, y + 3))
        draw.text((x + 5, y + TILE_H - 26), f"#{s + k} gt={t}", fill="black")
        draw.text((x + 5, y + TILE_H - 14), f"vlm={p}", fill="red")
    sheet.save(f"{OUT}/restoration_audit_{s // PER_SHEET}.png")
print("wrote", len(sample), "to", OUT)
