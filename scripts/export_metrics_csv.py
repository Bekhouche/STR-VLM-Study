"""Write results/per_dataset_metrics.csv: word accuracy, exact match and 1-NED (%) for every
model (and ablation run) and dataset, from results/paper_metrics.json (scripts/paper_data.py).
Exact match compares prediction and label after lowercasing only."""
import csv
import json

scores = json.load(open("results/paper_metrics.json"))["scores"]
with open("results/per_dataset_metrics.csv", "w", newline="") as f:
    w = csv.writer(f)
    w.writerow(["model", "dataset", "n", "word_accuracy", "exact_match", "one_minus_ned"])
    for model in sorted(scores):
        for dataset, v in scores[model].items():
            w.writerow([model, dataset, v["n"], round(v["acc"], 2), round(v["exact"], 2), round(v["ned"], 2)])
