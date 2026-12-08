"""Shared by the authors'-code evaluations of Table 6: the 18 datasets from the local TysirAI copies (the copies of
the STR board), and the prediction files of this study (predictions_realpairs/<name>.jsonl)."""
import json
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "scripts"))
import paper_data as pd  # noqa: E402

OUT_DIR = os.path.join(pd.ROOT, "predictions_realpairs")


def datasets():
    """(study dataset name, datasets.Dataset with image and text), for the 18 sets; ONLY_DATASETS (board names,
    comma-separated) keeps a subset for a quick check."""
    only = os.environ.get("ONLY_DATASETS")
    for d in only.split(",") if only else pd.BOARD_DATASETS:
        yield pd.study_name(d), pd.crops(d)


def write(name, results, test=False):
    """results: [(study dataset name, predictions, targets)] -> predictions_realpairs/<name>[_test].jsonl."""
    os.makedirs(OUT_DIR, exist_ok=True)
    path = os.path.join(OUT_DIR, f"{name}{'_test' if test else ''}.jsonl")
    with open(path + ".tmp", "w") as f:
        for dataset, preds, targets in results:
            for i, (p, t) in enumerate(zip(preds, targets)):
                f.write(json.dumps({"model": name, "dataset": dataset, "index": i, "prediction": p, "target": t}) + "\n")
    os.replace(path + ".tmp", path)
    print(name, "->", os.path.relpath(path, pd.ROOT))


def report(name, dataset, preds, targets):
    acc = sum(pd.alnum(p) == pd.alnum(t) for p, t in zip(preds, targets)) / len(targets)
    print(f"{name} {dataset} n={len(targets)} acc={100 * acc:.1f}", flush=True)
