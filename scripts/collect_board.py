"""Predictions of the study from the TysirAI STR board (tysirai/STR-Leaderboard-results) at a fixed tag.

Every number of the paper comes from these predictions. This script:

1. downloads the board predictions of the study's 27 models at TAG into board/<TAG>/<model>/<dataset>.jsonl;
2. writes them in the format of this study, predictions/tysirai_<model>.jsonl, one line per sample with
   model, dataset, index, prediction and target; the target is the label of the local TysirAI copy
   of the dataset (`tysirai data scan` first), the copy the board was scored on;
3. with --check, compares every complete local TysirAI run of these models (TYSIRAI_RUNS, default
   ~/.tysirai/runs) with the board, sample by sample, and writes results/board_check.json.

    python scripts/collect_board.py [--check]          # TAG=2026.6 by default
"""
import glob
import json
import os
import sys
import urllib.request

import paper_data as pd

TAG = os.environ.get("TAG", "2026.6")
REPO = "https://huggingface.co/datasets/tysirai/STR-Leaderboard-results"
BOARD_DIR = os.path.join(pd.ROOT, "board", TAG)
RUNS = os.environ.get("TYSIRAI_RUNS", os.path.expanduser("~/.tysirai/runs"))
# TysirAI name@version -> model name of the study (prediction files, paper_data.MODELS)
NAMES = {
    "VGG-CTC-STR@v1": "VGG-CTC-STR", "CRNN-STR@v1": "CRNN-STR", "VGG-BiLSTM-CTC-STR@v1": "VGG-BiLSTM-CTC-STR",
    "ResNet-CTC-STR@v1": "ResNet-CTC-STR",
    "CRNN-MJST-STR@v1": "CRNN-MJST-STR", "PBBN-CTC-MJST-STR@v1": "PBBN-CTC-STR", "PBBN-BiLSTM-MJST-STR@v1": "PBBN-BiLSTM-STR",
    "ResNet-TEncoder-SRN-STR@v1": "ResNet-TEncoder-SRN-STR",
    "TPS-ResNet-BiLSTM-CTC-STR@v1": "TPS-ResNet-BiLSTM-CTC-STR",
    "TPS-ResNet-BiLSTM-Attn-STR@v1": "TPS-ResNet-BiLSTM-Attn-STR",
    "TPS-ResNet-BiLSTM-Attn-CS-STR@v1": "TPS-ResNet-BiLSTM-Attn-CS-STR", "ASTER-STR@v1": "ASTER-STR",
    "MORAN-STR@v1": "MORAN-STR", "DAN-STR@v1": "DAN-STR", "MGP-STR-Base-STR@v1": "MGP-STR",
    "CLIP4STR-B-Synth-STR@v1": "CLIP4STR-B-STR", "PARSeq-STR@v1": "PARSeq-STR", "MAERec-B-STR@v1": "MAERec-B-STR",
    "ABINet-Synth-STR@v1": "ABINet-STR",  # the MJ+ST ABINet of the main tables (a rebuild model)
    "Florence-2-large-STR@v1": "Florence-2-large", "GOT-OCR-2.0-STR@v1": "GOT-OCR-2.0-hf",
    "Qwen3-VL-2B-STR@v1": "Qwen3-VL-2B-Instruct", "Qwen3-VL-8B-STR@v2": "Qwen3-VL-8B-Instruct",
    "Qwen2.5-VL-7B-STR@v2": "Qwen2.5-VL-7B-Instruct", "LLaVA-NeXT-Mistral-7B-STR@v2": "llava-v1.6-mistral-7b-hf",
    "InternVL3-8B-STR@v2": "InternVL3-8B-hf", "Qwen3-VL-32B-FP8-STR@v1": "Qwen3-VL-32B-Instruct-FP8",
}
_LABELS = {}


def labels(dataset):
    """{row index: label} of the local TysirAI copy of a board dataset (cached)."""
    if dataset not in _LABELS:
        _LABELS[dataset] = dict(enumerate(pd.crops(dataset)["text"]))
    return _LABELS[dataset]


def read(path):
    with open(path) as f:
        return [json.loads(line) for line in f if line.strip()]


def import_folder(folder, model, out_dir=pd.PRED_DIR, require_all=True):
    """<folder>/<dataset>.jsonl (sample_id, prediction[, label]) -> <out_dir>/tysirai_<model>.jsonl."""
    files = {os.path.basename(p)[:-len(".jsonl")]: p for p in glob.glob(os.path.join(folder, "*.jsonl"))}
    unknown = set(files) - set(pd.BOARD_DATASETS)
    assert not unknown, f"{folder}: unknown datasets {unknown}"
    if require_all:
        assert set(files) == set(pd.BOARD_DATASETS), f"{folder}: {len(files)} datasets, expected 18"
    os.makedirs(out_dir, exist_ok=True)
    out_path = os.path.join(out_dir, f"tysirai_{model}.jsonl")
    n = 0
    with open(out_path + ".tmp", "w") as out:
        for dataset in [d for d in pd.BOARD_DATASETS if d in files]:
            tgt = labels(dataset)
            rows = read(files[dataset])
            assert len(rows) == len(tgt), f"{model} {dataset}: {len(rows)} predictions, {len(tgt)} samples"
            split = pd.tysirai_split(dataset)[1]
            for r in rows:
                s, index = r["sample_id"].split("/")
                index = int(index)
                assert s == split, (dataset, r["sample_id"])
                if "label" in r:
                    assert r["label"] == tgt[index], (model, dataset, index, r["label"], tgt[index])
                out.write(json.dumps({"model": model, "dataset": pd.study_name(dataset), "index": index,
                                      "prediction": r["prediction"], "target": tgt[index]}) + "\n")
                n += 1
    os.replace(out_path + ".tmp", out_path)
    print(f"{model}: {n} predictions -> {os.path.relpath(out_path, pd.ROOT)}")


def download(name):
    model, version = name.split("@")
    folder = os.path.join(BOARD_DIR, model)
    os.makedirs(folder, exist_ok=True)
    for d in pd.BOARD_DATASETS:
        path = os.path.join(folder, f"{d}.jsonl")
        if not os.path.exists(path):
            url = f"{REPO}/resolve/{TAG}/predictions/tysirai/{model}/{version}/{d}.jsonl"
            urllib.request.urlretrieve(url, path + ".tmp")
            os.replace(path + ".tmp", path)
    return folder


def check_runs():
    """Sample-by-sample comparison of the complete local board runs with the board."""
    report = {}
    for run_json in sorted(glob.glob(os.path.join(RUNS, "*", "run.json"))):
        run = json.load(open(run_json))
        name = run["model"]["name"].split("/", 1)[1]
        if run.get("status") != "complete" or run.get("protocol") != "str/benchmark@v1" or name not in NAMES:
            continue
        preds = os.path.join(os.path.dirname(run_json), "predictions")
        done = {os.path.basename(p)[:-6] for p in glob.glob(os.path.join(preds, "*.jsonl"))}
        # runs with changed node arguments (keep-ratio, prompts) or on a subset of the datasets are not board runs
        if run["model"].get("overrides") or (run.get("identity") or {}).get("limit") or done != set(pd.BOARD_DATASETS):
            continue
        board = os.path.join(BOARD_DIR, name.split("@")[0])
        check, n = {}, 0
        for d in pd.BOARD_DATASETS:
            ours = {r["sample_id"]: r["prediction"] for r in read(os.path.join(preds, f"{d}.jsonl"))}
            pub = {r["sample_id"]: r["prediction"] for r in read(os.path.join(board, f"{d}.jsonl"))}
            assert ours.keys() == pub.keys(), (name, d)
            check[d] = sum(ours[k] != pub[k] for k in ours)
            n += len(pub)
        report[NAMES[name]] = {"tysirai": f"tysirai/{name}", "run": run["id"], "board_tag": TAG, "samples": n,
                               "differing": sum(check.values()), "differing_per_dataset": check}
        print(f"{name:34s} run {run['id']}: {sum(check.values())}/{n} predictions differ from the board")
    os.makedirs(pd.RESULTS, exist_ok=True)
    json.dump(report, open(os.path.join(pd.RESULTS, "board_check.json"), "w"), indent=1)


def main():
    for name, study in NAMES.items():
        import_folder(download(name), study)
    if "--check" in sys.argv:
        check_runs()


if __name__ == "__main__":
    main()
